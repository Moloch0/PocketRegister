#include "batch_bindings.hpp"
#include "binding_support.hpp"
#include "bindings.hpp"
#include "rmsd_alignment.hpp"
#include "tm_alignment.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pocketregister_native {
namespace py = pybind11;
namespace binding_detail {

namespace {

constexpr std::uint32_t all_relaxations = (1U << 4U) - 1U;

Mat3 transpose(const Mat3& matrix) {
    Mat3 result{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            result[row][column] = matrix[column][row];
        }
    }
    return result;
}

Vec3 negative_product(const Mat3& matrix, const Vec3& vector) {
    Vec3 result{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            result[row] -= matrix[row][column] * vector[column];
        }
    }
    return result;
}

}  // namespace

std::pair<std::size_t, std::size_t> pair_shape(
    const Coordinates& source, const Coordinates& target) {
    if (source.ndim() != 2 || target.ndim() != 2 ||
        source.shape(1) != 3 || target.shape(1) != 3) {
        throw std::invalid_argument(
            "alignment coordinates must have shape (N, 3)");
    }
    return {
        static_cast<std::size_t>(source.shape(0)),
        static_cast<std::size_t>(target.shape(0))};
}

AlignmentConfig read_alignment_config(const py::dict& options) {
    AlignmentConfig config;
    const auto objective = options["objective"].cast<std::string>();
    if (objective == "tm") {
        config.objective = ObjectiveKind::tm;
    } else if (objective != "rmsd") {
        throw std::invalid_argument("objective must be 'rmsd' or 'tm'");
    }
    config.coverage = options["coverage"].cast<std::optional<double>>();
    config.d0 = options["d0"].cast<std::optional<double>>();
    config.relaxation = options["relaxation"].cast<std::optional<bool>>();
    config.beam_size = options["beam_size"].cast<std::size_t>();
    config.profile_seed = options["profile_seed"].cast<bool>();
    config.pca_seeds = options["pca_seeds"].cast<std::size_t>();
    config.tm_iterations = options["tm_iterations"].cast<int>();
    config.tolerance = options["tolerance"].cast<double>();

    if (config.beam_size == 0) {
        throw std::invalid_argument("beam_size must be positive");
    }
    if (config.pca_seeds == 0 || config.pca_seeds > 4) {
        throw std::invalid_argument("pca_seeds must be in [1, 4]");
    }
    if (config.tm_iterations < 0) {
        throw std::invalid_argument("tm_iterations must be nonnegative");
    }
    if (!std::isfinite(config.tolerance) || config.tolerance < 0) {
        throw std::invalid_argument("tolerance must be finite and nonnegative");
    }
    if (config.objective == ObjectiveKind::tm) {
        if (!config.d0) {
            throw std::invalid_argument(
                "d0 is required for objective='tm'");
        }
        const double d0 = *config.d0;
        if (!(d0 > 0) || !std::isfinite(d0 * d0)) {
            throw std::invalid_argument(
                "d0 must be positive with a finite positive square");
        }
    }
    return config;
}

std::size_t coverage_count(
    const AlignmentConfig& config,
    std::size_t source_count, std::size_t target_count,
    const std::string& context) {
    const std::size_t smaller = std::min(source_count, target_count);
    const std::size_t larger = std::max(source_count, target_count);
    if (smaller == 0) {
        throw std::invalid_argument(context + " requires nonempty point clouds");
    }
    if (!config.coverage) {
        return smaller;
    }
    const double coverage = *config.coverage;
    if (!std::isfinite(coverage) || !(coverage > 0 && coverage <= 1)) {
        throw std::invalid_argument("coverage must satisfy 0 < coverage <= 1");
    }
    const auto matched = static_cast<std::size_t>(std::ceil(
        coverage * static_cast<double>(larger)));
    if (matched == 0 || matched > smaller) {
        throw std::invalid_argument(
            "coverage is infeasible for " + context + "; maximum is " +
            std::to_string(
                static_cast<double>(smaller) / static_cast<double>(larger)));
    }
    return matched;
}

std::size_t cross_seed_beam_size(const AlignmentConfig& config) {
    if (config.profile_seed && config.pca_seeds != 4) {
        throw std::invalid_argument(
            "profile_seed requires pca_seeds=4");
    }
    return config.profile_seed ? 4 : 1;
}

std::uint32_t relaxation_mask(
    const AlignmentConfig& config,
    std::size_t source_count, std::size_t target_count,
    std::size_t matched_count) {
    const bool compatible =
        !config.profile_seed && source_count == target_count &&
        matched_count == source_count;
    const bool enabled = config.relaxation.value_or(compatible);
    if (enabled && !compatible) {
        throw std::invalid_argument(
            "relaxation requires complete equal-size matching without profile_seed");
    }
    if (!enabled && config.beam_size != 1) {
        throw std::invalid_argument(
            "beam_size other than 1 requires relaxation=True");
    }
    return enabled ? all_relaxations : 0;
}

void restore_input_order(
    Alignment& alignment, bool swapped, std::size_t original_source_count) {
    if (!swapped) {
        return;
    }
    const Mat3 inverse_rotation = transpose(alignment.transform.rotation);
    alignment.transform.translation = negative_product(
        inverse_rotation, alignment.transform.translation);
    alignment.transform.rotation = inverse_rotation;

    std::vector<std::size_t> reverse(
        original_source_count, unmatched_index);
    for (std::size_t row = 0; row < alignment.assignment.size(); ++row) {
        const std::size_t column = alignment.assignment[row];
        if (column != unmatched_index) {
            reverse[column] = row;
        }
    }
    alignment.assignment = std::move(reverse);
}

py::dict public_result(
    const AlignmentConfig& config, Alignment alignment,
    std::int64_t elapsed_ns, std::size_t steps,
    std::size_t unique_assignments) {
    py::array_t<double> rotation(
        {py::ssize_t{3}, py::ssize_t{3}});
    py::array_t<double> translation(3);
    py::array_t<py::ssize_t> assignment(
        static_cast<py::ssize_t>(alignment.assignment.size()));
    for (py::ssize_t row = 0; row < 3; ++row) {
        std::copy(
            alignment.transform.rotation[row].begin(),
            alignment.transform.rotation[row].end(),
            rotation.mutable_data(row));
    }
    std::copy(
        alignment.transform.translation.begin(),
        alignment.transform.translation.end(),
        translation.mutable_data());
    for (std::size_t row = 0; row < alignment.assignment.size(); ++row) {
        assignment.mutable_data()[row] =
            alignment.assignment[row] == unmatched_index
            ? py::ssize_t{-1}
            : static_cast<py::ssize_t>(alignment.assignment[row]);
    }

    py::dict result;
    result["objective"] =
        config.objective == ObjectiveKind::rmsd ? "rmsd" : "tm";
    result["rmsd"] = alignment.rmsd;
    result["tm_score"] = py::cast(alignment.tm_score);
    result["loss"] = alignment.loss;
    result["matched_count"] = assignment_cardinality(alignment.assignment);
    result["elapsed_ns"] = elapsed_ns;
    result["steps"] = steps;
    result["unique_assignments"] = unique_assignments;
    result["rotation"] = std::move(rotation);
    result["translation"] = std::move(translation);
    result["assignment"] = std::move(assignment);
    return result;
}

}  // namespace binding_detail

namespace {

py::dict align(
    const binding_detail::Coordinates& original_source,
    const binding_detail::Coordinates& original_target,
    const py::dict& option_values) {
    using namespace binding_detail;
    const AlignmentConfig config = read_alignment_config(option_values);
    const auto [original_source_count, original_target_count] =
        pair_shape(original_source, original_target);
    const bool swapped = original_source_count > original_target_count;
    const auto& source = swapped ? original_target : original_source;
    const auto& target = swapped ? original_source : original_target;
    const std::size_t source_count = std::min(
        original_source_count, original_target_count);
    const std::size_t target_count = std::max(
        original_source_count, original_target_count);
    const std::size_t matched = coverage_count(
        config, source_count, target_count);

    Alignment alignment;
    std::int64_t elapsed_ns = 0;
    std::size_t steps = 0;
    std::size_t unique_assignments = 0;
    if (config.objective == ObjectiveKind::rmsd) {
        const std::size_t cross_seed = cross_seed_beam_size(config);
        const std::uint32_t relaxations = relaxation_mask(
            config, source_count, target_count, matched);
        RMSDAlignmentRun result;
        {
            py::gil_scoped_release release;
            result = detail::align_rmsd(
                source.data(), source_count,
                target.data(), target_count,
                matched, relaxations, config.beam_size,
                config.profile_seed, config.pca_seeds, cross_seed);
        }
        alignment = std::move(result.best);
        elapsed_ns = result.total_ns;
        steps = result.steps;
        unique_assignments = result.unique_assignments;
    } else {
        Objective objective;
        objective.kind = ObjectiveKind::tm;
        objective.d0 = config.d0;
        AlignmentOptions options;
        options.tm_mm_iterations = config.tm_iterations;
        options.mm_tolerance = config.tolerance;
        AlignmentRun result;
        {
            py::gil_scoped_release release;
            result = detail::align_tm(
                source.data(), source_count,
                target.data(), target_count,
                matched, objective, options);
        }
        alignment = std::move(result.best);
        elapsed_ns = result.total_ns;
        steps = result.steps;
        unique_assignments = result.unique_assignments;
    }
    restore_input_order(alignment, swapped, original_source_count);
    return public_result(
        config, std::move(alignment), elapsed_ns, steps,
        unique_assignments);
}

}  // namespace

void bind(py::module_& module) {
    module.def(
        "align", &align,
        py::arg("source"), py::arg("target"), py::arg("options"));
    bind_batch(module);
}

}  // namespace pocketregister_native
