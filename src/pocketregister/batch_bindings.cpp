#include "batch_bindings.hpp"
#include "binding_support.hpp"
#include "cloud.hpp"
#include "rmsd_alignment.hpp"
#include "tm_alignment.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pocketregister_native {
namespace py = pybind11;
namespace {

using binding_detail::CArray;
using binding_detail::Coordinates;
using binding_detail::AlignmentConfig;

struct PairSpec {
    std::int64_t left = 0;
    std::int64_t right = 0;
    std::size_t source_count = 0;
    std::size_t target_count = 0;
    std::size_t matched_count = 0;
    bool swapped = false;
    std::uint32_t relaxation_mask = 0;
};

struct PairResult {
    double rmsd = 0;
    std::optional<double> tm_score;
    double loss = 0;
    std::uint32_t matched_count = 0;
    std::int64_t elapsed_ns = 0;
    std::size_t steps = 0;
    std::size_t unique_assignments = 0;
    std::optional<Alignment> alignment;
};

int thread_count(int requested, py::ssize_t pair_count) {
    if (requested < -1) {
        throw std::invalid_argument("num_threads must be -1, 0, or positive");
    }
#ifdef _OPENMP
    const int available = std::max(omp_get_max_threads(), 1);
    const int selected = requested == -1
        ? available
        : requested == 0 ? 1 : std::min(requested, available);
    return static_cast<int>(std::clamp<py::ssize_t>(
        pair_count, 1, std::max(selected, 1)));
#else
    static_cast<void>(pair_count);
    return 1;
#endif
}

py::dict align_pairs(
    const Coordinates& coordinates,
    const CArray<std::int64_t>& offsets,
    const CArray<std::int64_t>& pairs,
    const py::dict& option_values,
    int num_threads,
    bool return_alignment) {
    if (coordinates.ndim() != 2 || coordinates.shape(1) != 3) {
        throw std::invalid_argument(
            "coordinates must have shape (total_points, 3)");
    }
    if (offsets.ndim() != 1 || offsets.size() == 0) {
        throw std::invalid_argument(
            "offsets must have shape (nodes + 1,)");
    }
    if (pairs.ndim() != 2 || pairs.shape(1) != 2) {
        throw std::invalid_argument(
            "pairs must have shape (pair_count, 2)");
    }

    const AlignmentConfig config =
        binding_detail::read_alignment_config(option_values);
    const auto node_count = offsets.size() - 1;
    const auto pair_count = pairs.shape(0);
    const int threads = thread_count(num_threads, pair_count);
    const auto* boundaries = offsets.data();
    const auto* indices = pairs.data();
    const auto* points = coordinates.data();
    for (py::ssize_t index = 0; index < coordinates.size(); ++index) {
        if (!std::isfinite(points[index])) {
            throw std::invalid_argument(
                "alignment coordinates must be finite");
        }
    }
    if (boundaries[0] != 0 ||
        boundaries[node_count] != coordinates.shape(0)) {
        throw std::invalid_argument(
            "offsets must span the coordinate array");
    }
    for (py::ssize_t node = 0; node < node_count; ++node) {
        if (boundaries[node + 1] <= boundaries[node]) {
            throw std::invalid_argument(
                "offsets must describe nonempty nodes in increasing order");
        }
    }

    const std::size_t cross_seed =
        config.objective == ObjectiveKind::rmsd
        ? binding_detail::cross_seed_beam_size(config) : 1;
    std::vector<unsigned char> used_nodes(node_count);
    std::vector<PairSpec> specs(static_cast<std::size_t>(pair_count));
    for (py::ssize_t index = 0; index < pair_count; ++index) {
        PairSpec& spec = specs[static_cast<std::size_t>(index)];
        spec.left = indices[2 * index];
        spec.right = indices[2 * index + 1];
        if (spec.left < 0 || spec.right < 0 ||
            spec.left >= node_count || spec.right >= node_count) {
            throw std::invalid_argument(
                "pairs contains an out-of-range node index at pair " +
                std::to_string(index));
        }
        spec.source_count = static_cast<std::size_t>(
            boundaries[spec.left + 1] - boundaries[spec.left]);
        spec.target_count = static_cast<std::size_t>(
            boundaries[spec.right + 1] - boundaries[spec.right]);
        spec.matched_count = binding_detail::coverage_count(
            config, spec.source_count, spec.target_count,
            "pair " + std::to_string(index));
        spec.swapped = spec.source_count > spec.target_count;
        if (config.objective == ObjectiveKind::rmsd) {
            spec.relaxation_mask = binding_detail::relaxation_mask(
                config,
                std::min(spec.source_count, spec.target_count),
                std::max(spec.source_count, spec.target_count),
                spec.matched_count);
        }
        used_nodes[static_cast<std::size_t>(spec.left)] = 1;
        used_nodes[static_cast<std::size_t>(spec.right)] = 1;
    }

    Objective tm_objective;
    tm_objective.kind = ObjectiveKind::tm;
    tm_objective.d0 = config.d0;
    AlignmentOptions tm_options;
    tm_options.tm_mm_iterations = config.tm_iterations;
    tm_options.mm_tolerance = config.tolerance;

    std::vector<PairResult> results(static_cast<std::size_t>(pair_count));
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(pair_count));
    std::int64_t preparation_elapsed_ns = 0;
    {
        py::gil_scoped_release release;
        std::vector<detail::PreparedCloud> prepared;
        std::vector<std::exception_ptr> preparation_errors;
        prepared.resize(static_cast<std::size_t>(node_count));
        preparation_errors.resize(static_cast<std::size_t>(node_count));
        const auto preparation_start = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads) if(threads > 1)
#endif
        for (py::ssize_t node = 0; node < node_count; ++node) {
            if (!used_nodes[static_cast<std::size_t>(node)]) {
                continue;
            }
            try {
                const auto count = static_cast<std::size_t>(
                    boundaries[node + 1] - boundaries[node]);
                auto& cloud = prepared[static_cast<std::size_t>(node)];
                cloud = detail::center(
                    points + 3 * boundaries[node], count, true);
                detail::prepare_pca_axes(cloud);
                if (config.objective == ObjectiveKind::rmsd &&
                    config.profile_seed && count > 1) {
                    cloud.distance_profiles =
                        detail::distance_profiles(cloud);
                }
            } catch (...) {
                preparation_errors[static_cast<std::size_t>(node)] =
                    std::current_exception();
            }
        }
        preparation_elapsed_ns = static_cast<std::int64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - preparation_start).count());

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads) if(threads > 1)
#endif
        for (py::ssize_t index = 0; index < pair_count; ++index) {
            try {
                const PairSpec& spec = specs[static_cast<std::size_t>(index)];
                PairResult& output = results[static_cast<std::size_t>(index)];
                const auto internal_source_node =
                    spec.swapped ? spec.right : spec.left;
                const auto internal_target_node =
                    spec.swapped ? spec.left : spec.right;
                const auto source_node = static_cast<std::size_t>(
                    internal_source_node);
                const auto target_node = static_cast<std::size_t>(
                    internal_target_node);
                if (preparation_errors[source_node]) {
                    std::rethrow_exception(preparation_errors[source_node]);
                }
                if (preparation_errors[target_node]) {
                    std::rethrow_exception(preparation_errors[target_node]);
                }

                if (config.objective == ObjectiveKind::rmsd) {
                    RMSDAlignmentRun result = detail::align_rmsd_prepared(
                        prepared[source_node], prepared[target_node],
                        spec.matched_count, spec.relaxation_mask,
                        config.beam_size, config.profile_seed,
                        config.pca_seeds, cross_seed);
                    Alignment alignment = std::move(result.best);
                    output.elapsed_ns = result.total_ns;
                    output.steps = result.steps;
                    output.unique_assignments = result.unique_assignments;
                    binding_detail::restore_input_order(
                        alignment, spec.swapped, spec.source_count);
                    output.rmsd = alignment.rmsd;
                    output.tm_score = alignment.tm_score;
                    output.loss = alignment.loss;
                    output.matched_count = static_cast<std::uint32_t>(
                        assignment_cardinality(alignment.assignment));
                    if (return_alignment) {
                        output.alignment.emplace(std::move(alignment));
                    }
                } else {
                    AlignmentRun result =
                        detail::align_tm_prepared(
                        prepared[source_node], prepared[target_node],
                        spec.matched_count, tm_objective,
                        tm_options);
                    Alignment alignment = std::move(result.best);
                    output.elapsed_ns = result.total_ns;
                    output.steps = result.steps;
                    output.unique_assignments = result.unique_assignments;
                    binding_detail::restore_input_order(
                        alignment, spec.swapped, spec.source_count);
                    output.rmsd = alignment.rmsd;
                    output.tm_score = alignment.tm_score;
                    output.loss = alignment.loss;
                    output.matched_count = static_cast<std::uint32_t>(
                        assignment_cardinality(alignment.assignment));
                    if (return_alignment) {
                        output.alignment.emplace(std::move(alignment));
                    }
                }
            } catch (...) {
                errors[static_cast<std::size_t>(index)] =
                    std::current_exception();
            }
        }
    }
    for (const auto& error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }

    py::array_t<double> rmsd(pair_count);
    py::array_t<double> loss(pair_count);
    py::array_t<std::int64_t> elapsed_ns(pair_count);
    py::array_t<std::uint64_t> steps(pair_count);
    py::array_t<std::uint64_t> unique_assignments(pair_count);
    py::array_t<std::uint32_t> matched_count(pair_count);
    py::array_t<double> tm_score(
        config.objective == ObjectiveKind::tm ? pair_count : 0);
    for (py::ssize_t index = 0; index < pair_count; ++index) {
        const PairResult& result = results[static_cast<std::size_t>(index)];
        rmsd.mutable_data()[index] = result.rmsd;
        loss.mutable_data()[index] = result.loss;
        elapsed_ns.mutable_data()[index] = result.elapsed_ns;
        steps.mutable_data()[index] = result.steps;
        unique_assignments.mutable_data()[index] = result.unique_assignments;
        matched_count.mutable_data()[index] = result.matched_count;
        if (config.objective == ObjectiveKind::tm) {
            tm_score.mutable_data()[index] = *result.tm_score;
        }
    }

    py::dict output;
    output["objective"] =
        config.objective == ObjectiveKind::rmsd ? "rmsd" : "tm";
    output["rmsd"] = std::move(rmsd);
    output["tm_score"] = config.objective == ObjectiveKind::tm
        ? py::object(std::move(tm_score)) : py::object(py::none());
    output["loss"] = std::move(loss);
    output["elapsed_ns"] = std::move(elapsed_ns);
    output["matched_count"] = std::move(matched_count);
    output["steps"] = std::move(steps);
    output["unique_assignments"] = std::move(unique_assignments);
    output["preparation_elapsed_ns"] = preparation_elapsed_ns;

    if (!return_alignment) {
        output["rotation"] = py::none();
        output["translation"] = py::none();
        output["assignment"] = py::none();
        output["assignment_offsets"] = py::none();
        return output;
    }

    py::array_t<double> rotation(
        {pair_count, py::ssize_t{3}, py::ssize_t{3}});
    py::array_t<double> translation(
        {pair_count, py::ssize_t{3}});
    py::array_t<std::uint64_t> assignment_offsets(pair_count + 1);
    auto* assignment_offsets_data = assignment_offsets.mutable_data();
    assignment_offsets_data[0] = 0;
    for (py::ssize_t index = 0; index < pair_count; ++index) {
        assignment_offsets_data[index + 1] =
            assignment_offsets_data[index] +
            results[static_cast<std::size_t>(index)]
                .alignment->assignment.size();
    }
    py::array_t<py::ssize_t> assignment(
        static_cast<py::ssize_t>(assignment_offsets_data[pair_count]));
    for (py::ssize_t index = 0; index < pair_count; ++index) {
        const Alignment& alignment =
            *results[static_cast<std::size_t>(index)].alignment;
        for (py::ssize_t row = 0; row < 3; ++row) {
            std::copy(
                alignment.transform.rotation[row].begin(),
                alignment.transform.rotation[row].end(),
                rotation.mutable_data(index, row));
        }
        std::copy(
            alignment.transform.translation.begin(),
            alignment.transform.translation.end(),
            translation.mutable_data(index));
        auto* assignment_data = assignment.mutable_data() +
            assignment_offsets_data[index];
        for (std::size_t row = 0;
             row < alignment.assignment.size(); ++row) {
            assignment_data[row] =
                alignment.assignment[row] == unmatched_index
                ? py::ssize_t{-1}
                : static_cast<py::ssize_t>(alignment.assignment[row]);
        }
    }
    output["rotation"] = std::move(rotation);
    output["translation"] = std::move(translation);
    output["assignment"] = std::move(assignment);
    output["assignment_offsets"] = std::move(assignment_offsets);
    return output;
}

}  // namespace

void bind_batch(py::module_& module) {
    module.def(
        "align_pairs", &align_pairs,
        py::arg("coordinates"), py::arg("offsets"), py::arg("pairs"),
        py::arg("options"), py::arg("num_threads") = 8,
        py::arg("return_alignment") = false);
}

}  // namespace pocketregister_native
