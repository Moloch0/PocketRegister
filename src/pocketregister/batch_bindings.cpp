#include "alignment.hpp"
#include "batch_bindings.hpp"
#include "binding_support.hpp"
#include "rmsd_search.hpp"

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

struct BatchScores {
    BatchScores(py::ssize_t count, bool tm_objective)
        : rmsd(count), loss(count), tm(tm_objective ? count : 0), sinkhorn_iterations(count),
          budget_stages(count), numerical_failure_stages(count), has_tm_score(tm_objective),
          rmsd_data(rmsd.mutable_data()), loss_data(loss.mutable_data()),
          tm_data(tm_objective ? tm.mutable_data() : nullptr),
          sinkhorn_data(sinkhorn_iterations.mutable_data()),
          budget_data(budget_stages.mutable_data()),
          failure_data(numerical_failure_stages.mutable_data()) {}

    void store(py::ssize_t index, const Alignment& result) {
        rmsd_data[index] = result.rmsd;
        loss_data[index] = result.loss;
        if (tm_data) tm_data[index] = *result.tm_score;
        sinkhorn_data[index] = 0;
        budget_data[index] = 0;
        failure_data[index] = 0;
        for (const TransportStage& stage : result.transport_stages) {
            sinkhorn_data[index] += stage.sinkhorn_iterations;
            budget_data[index] += stage.stop == StopReason::budget;
            failure_data[index] += stage.stop == StopReason::numerical_failure;
        }
    }

    py::dict as_dict() {
        py::dict result;
        result["rmsd"] = std::move(rmsd);
        result["loss"] = std::move(loss);
        result["tm_score"] = has_tm_score ? py::object(std::move(tm)) : py::object(py::none());
        result["sinkhorn_iterations"] = std::move(sinkhorn_iterations);
        result["budget_stages"] = std::move(budget_stages);
        result["numerical_failure_stages"] = std::move(numerical_failure_stages);
        return result;
    }

    py::array_t<double> rmsd, loss, tm;
    py::array_t<std::uint64_t> sinkhorn_iterations;
    py::array_t<std::uint8_t> budget_stages, numerical_failure_stages;
    bool has_tm_score;
    double* rmsd_data;
    double* loss_data;
    double* tm_data;
    std::uint64_t* sinkhorn_data;
    std::uint8_t* budget_data;
    std::uint8_t* failure_data;
};

py::object score_transport_pairs(
    const Coordinates& coordinates, const CArray<std::int64_t>& offsets,
    const CArray<std::int64_t>& pairs, const py::dict& objective_values,
    const py::dict& initialization_values, const py::dict& option_values,
    int num_threads, bool rmsd_tm) {
    if (coordinates.ndim() != 2 || coordinates.shape(1) != 3) {
        throw std::invalid_argument("coordinates must have shape (total_points, 3)");
    }
    if (offsets.ndim() != 1 || offsets.size() == 0 ||
        pairs.ndim() != 2 || pairs.shape(1) != 2) {
        throw std::invalid_argument(
            "offsets must have shape (nodes + 1,) and pairs must have shape (B, 2)");
    }
    if (num_threads < 0) {
        throw std::invalid_argument("num_threads must be nonnegative");
    }
    const Objective objective = binding_detail::read_objective(objective_values);
    const Initialization initialization =
        binding_detail::read_initialization(initialization_values);
    const TransportOptions options = binding_detail::read_transport_options(option_values);
    const auto node_count = offsets.size() - 1;
    const auto pair_count = pairs.shape(0);
    const auto* boundaries = offsets.data();
    const auto* indices = pairs.data();
    const auto* points = coordinates.data();
    if (boundaries[0] != 0 || boundaries[node_count] != coordinates.shape(0)) {
        throw std::invalid_argument("offsets must span the coordinate array");
    }
    for (py::ssize_t node = 0; node < node_count; ++node) {
        if (boundaries[node + 1] <= boundaries[node]) {
            throw std::invalid_argument(
                "offsets must describe nonempty nodes in increasing order");
        }
    }
    std::vector<unsigned char> used_nodes(node_count);
    for (py::ssize_t index = 0; index < pair_count; ++index) {
        const auto left = indices[2 * index];
        const auto right = indices[2 * index + 1];
        if (left < 0 || right < 0 || left >= node_count || right >= node_count) {
            throw std::invalid_argument(
                "out-of-range node index at alignment pair " + std::to_string(index));
        }
        if (boundaries[left + 1] - boundaries[left] !=
            boundaries[right + 1] - boundaries[right]) {
            throw std::invalid_argument(
                "unequal point counts at alignment pair " + std::to_string(index));
        }
        used_nodes[left] = used_nodes[right] = 1;
    }
    detail::validate_transport(objective, initialization, options);

    const bool is_tm = objective.kind == ObjectiveKind::tm;
    if (rmsd_tm && !is_tm) {
        throw std::invalid_argument("RMSD/TM pair alignment requires a TM objective");
    }
    BatchScores scores(pair_count, is_tm);
    std::optional<BatchScores> rmsd_scores;
    if (rmsd_tm) rmsd_scores.emplace(pair_count, false);
    std::vector<std::exception_ptr> errors(pair_count);
#ifdef _OPENMP
    const int available = omp_get_max_threads();
    const int requested = num_threads == 0 ? available : std::min(num_threads, available);
    const auto threads = static_cast<int>(
        std::clamp<py::ssize_t>(pair_count, 1, requested));
#endif
    {
        py::gil_scoped_release release;
        std::vector<detail::PreparedCloud> prepared(node_count);
        std::vector<std::exception_ptr> preparation_errors(node_count);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads) if(threads > 1)
#endif
        for (py::ssize_t node = 0; node < node_count; ++node) {
            if (!used_nodes[node]) continue;
            try {
                const auto size = static_cast<std::size_t>(
                    boundaries[node + 1] - boundaries[node]);
                prepared[node] = detail::prepare_cloud(
                    points + 3 * boundaries[node], size, initialization);
            } catch (...) {
                preparation_errors[node] = std::current_exception();
            }
        }
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) if(threads > 1)
#endif
        {
            MatchWorkspace workspace;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
            for (py::ssize_t index = 0; index < pair_count; ++index) {
                try {
                    const auto left = indices[2 * index];
                    const auto right = indices[2 * index + 1];
                    if (preparation_errors[left]) {
                        std::rethrow_exception(preparation_errors[left]);
                    }
                    if (preparation_errors[right]) {
                        std::rethrow_exception(preparation_errors[right]);
                    }
                    if (rmsd_scores) {
                        const auto [rmsd, tm] = detail::align_prepared_transport_rmsd_tm(
                            prepared[left], prepared[right], objective,
                            initialization, options, workspace);
                        rmsd_scores->store(index, rmsd);
                        scores.store(index, tm);
                    } else {
                        scores.store(index, detail::align_prepared_transport(
                            prepared[left], prepared[right], objective,
                            initialization, options, workspace));
                    }
                } catch (...) {
                    errors[index] = std::current_exception();
                }
            }
        }
    }
    for (const auto& error : errors) {
        if (error) std::rethrow_exception(error);
    }
    if (rmsd_scores) {
        return py::make_tuple(rmsd_scores->as_dict(), scores.as_dict());
    }
    return scores.as_dict();
}

py::dict search_rmsd_pairs(
    const Coordinates& coordinates, const CArray<std::int64_t>& offsets,
    const CArray<std::int64_t>& pairs, double coverage, int num_threads,
    std::size_t pca_seed_count, std::size_t cross_seed_beam_size,
    std::uint32_t relaxation_mask, std::size_t beam_size) {
    if (coordinates.ndim() != 2 || coordinates.shape(1) != 3) {
        throw std::invalid_argument("coordinates must have shape (total_points, 3)");
    }
    if (offsets.ndim() != 1 || offsets.size() == 0 ||
        pairs.ndim() != 2 || pairs.shape(1) != 2) {
        throw std::invalid_argument(
            "offsets must have shape (nodes + 1,) and pairs must have shape (B, 2)");
    }
    if (!std::isfinite(coverage) || !(coverage > 0.0 && coverage <= 1.0)) {
        throw std::invalid_argument("coverage must satisfy 0 < coverage <= 1");
    }
    if (num_threads < 0) {
        throw std::invalid_argument("num_threads must be nonnegative");
    }
    if (pca_seed_count == 0 || pca_seed_count > 4) {
        throw std::invalid_argument("pca seed count must be in [1, 4]");
    }
    if (cross_seed_beam_size == 0 || cross_seed_beam_size > pca_seed_count) {
        throw std::invalid_argument("cross-seed beam must be in [1, pca seed count]");
    }
    const auto node_count = offsets.size() - 1;
    const auto pair_count = pairs.shape(0);
    const auto* boundaries = offsets.data();
    const auto* indices = pairs.data();
    const auto* points = coordinates.data();
    if (boundaries[0] != 0 || boundaries[node_count] != coordinates.shape(0)) {
        throw std::invalid_argument("offsets must span the coordinate array");
    }

    std::vector<unsigned char> used_nodes(node_count);
    std::vector<std::size_t> matched_counts(pair_count);
    for (py::ssize_t index = 0; index < pair_count; ++index) {
        const auto left = indices[2 * index];
        const auto right = indices[2 * index + 1];
        if (left < 0 || right < 0 || left >= node_count || right >= node_count) {
            throw std::invalid_argument(
                "out-of-range node index at alignment pair " + std::to_string(index));
        }
        const auto source_count = static_cast<std::size_t>(
            boundaries[left + 1] - boundaries[left]);
        const auto target_count = static_cast<std::size_t>(
            boundaries[right + 1] - boundaries[right]);
        if (source_count == 0 || target_count == 0) {
            throw std::invalid_argument("alignment pairs must reference nonempty nodes");
        }
        const auto matched = static_cast<std::size_t>(std::ceil(
            coverage * static_cast<double>(std::max(source_count, target_count))));
        if (matched == 0 || matched > std::min(source_count, target_count)) {
            throw std::invalid_argument(
                "coverage is infeasible for alignment pair " + std::to_string(index));
        }
        matched_counts[index] = matched;
        used_nodes[left] = used_nodes[right] = 1;
    }

    py::array_t<double> rmsd(pair_count), loss(pair_count), elapsed_ns(pair_count);
    py::array_t<std::uint64_t> steps(pair_count), unique_assignments(pair_count);
    py::array_t<std::uint32_t> matched(pair_count);
    py::array_t<float> pca_fitted_rmsd({pair_count, py::ssize_t{4}});
    auto* rmsd_data = rmsd.mutable_data();
    auto* loss_data = loss.mutable_data();
    auto* elapsed_data = elapsed_ns.mutable_data();
    auto* steps_data = steps.mutable_data();
    auto* unique_data = unique_assignments.mutable_data();
    auto* matched_data = matched.mutable_data();
    auto* pca_fitted_data = pca_fitted_rmsd.mutable_data();

#ifdef _OPENMP
    const int available = omp_get_max_threads();
    const int requested = num_threads == 0 ? available : std::min(num_threads, available);
    const auto threads = static_cast<int>(
        std::clamp<py::ssize_t>(pair_count, 1, requested));
#endif
    std::vector<std::exception_ptr> preparation_errors(node_count);
    std::vector<std::exception_ptr> errors(pair_count);
    std::vector<std::vector<float>> fitted_rmsd_trace(pair_count);
    std::vector<std::vector<std::uint16_t>> query_count_trace(pair_count);
    {
        py::gil_scoped_release release;
        std::vector<detail::PreparedCloud> prepared(node_count);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads) if(threads > 1)
#endif
        for (py::ssize_t node = 0; node < node_count; ++node) {
            if (!used_nodes[node]) continue;
            try {
                const auto size = static_cast<std::size_t>(
                    boundaries[node + 1] - boundaries[node]);
                prepared[node] = detail::center(
                    points + 3 * boundaries[node], size, true);
                detail::prepare_pca_axes(prepared[node]);
            } catch (...) {
                preparation_errors[node] = std::current_exception();
            }
        }
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) if(threads > 1)
#endif
        {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
            for (py::ssize_t index = 0; index < pair_count; ++index) {
                try {
                    const auto left = indices[2 * index];
                    const auto right = indices[2 * index + 1];
                    if (preparation_errors[left]) {
                        std::rethrow_exception(preparation_errors[left]);
                    }
                    if (preparation_errors[right]) {
                        std::rethrow_exception(preparation_errors[right]);
                    }
                    const auto start = std::chrono::steady_clock::now();
                    auto& source = prepared[left].points.size() <= prepared[right].points.size()
                        ? prepared[left] : prepared[right];
                    auto& target = prepared[left].points.size() <= prepared[right].points.size()
                        ? prepared[right] : prepared[left];
                    auto result = detail::search_rmsd_prepared(
                        source, target, matched_counts[index],
                        relaxation_mask, beam_size, false,
                        pca_seed_count, cross_seed_beam_size);
                    elapsed_data[index] = std::chrono::duration_cast<
                        std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - start).count();
                    rmsd_data[index] = result.best.rmsd;
                    loss_data[index] = result.best.loss;
                    steps_data[index] = result.steps.size();
                    unique_data[index] = result.unique_assignments;
                    matched_data[index] = static_cast<std::uint32_t>(
                        matched_counts[index]);
                    for (std::size_t pca_index = 0; pca_index < 4; ++pca_index) {
                        pca_fitted_data[4 * index + pca_index] =
                            static_cast<float>(
                                result.pca_screening_fitted_rmsd[pca_index]);
                    }
                    auto& fitted_trace = fitted_rmsd_trace[index];
                    auto& query_trace = query_count_trace[index];
                    fitted_trace.reserve(result.steps.size());
                    query_trace.reserve(result.steps.size());
                    std::size_t query_count = result.cross_seed_screening_queries;
                    for (const auto& step : result.steps) {
                        if (!step.rotation_cache_hit) {
                            ++query_count;
                        }
                        fitted_trace.push_back(
                            static_cast<float>(step.fitted_rmsd));
                        query_trace.push_back(
                            static_cast<std::uint16_t>(query_count));
                    }
                } catch (...) {
                    errors[index] = std::current_exception();
                }
            }
        }
    }
    for (const auto& error : errors) {
        if (error) std::rethrow_exception(error);
    }

    py::array_t<std::uint64_t> trace_offsets(pair_count + 1);
    auto* trace_offsets_data = trace_offsets.mutable_data();
    trace_offsets_data[0] = 0;
    for (py::ssize_t index = 0; index < pair_count; ++index) {
        trace_offsets_data[index + 1] = trace_offsets_data[index]
            + fitted_rmsd_trace[index].size();
    }
    const auto trace_count = static_cast<py::ssize_t>(
        trace_offsets_data[pair_count]);
    py::array_t<float> trace_fitted_rmsd(trace_count);
    py::array_t<std::uint16_t> trace_query_count(trace_count);
    auto* trace_fitted_data = trace_fitted_rmsd.mutable_data();
    auto* trace_query_data = trace_query_count.mutable_data();
    for (py::ssize_t index = 0; index < pair_count; ++index) {
        const auto offset = static_cast<std::size_t>(trace_offsets_data[index]);
        std::copy(
            fitted_rmsd_trace[index].begin(), fitted_rmsd_trace[index].end(),
            trace_fitted_data + offset);
        std::copy(
            query_count_trace[index].begin(), query_count_trace[index].end(),
            trace_query_data + offset);
    }

    py::dict result;
    result["rmsd"] = std::move(rmsd);
    result["loss"] = std::move(loss);
    result["elapsed_ns"] = std::move(elapsed_ns);
    result["steps"] = std::move(steps);
    result["unique_assignments"] = std::move(unique_assignments);
    result["matched_count"] = std::move(matched);
    result["pca_fitted_rmsd"] = std::move(pca_fitted_rmsd);
    result["trace_offsets"] = std::move(trace_offsets);
    result["trace_fitted_rmsd"] = std::move(trace_fitted_rmsd);
    result["trace_query_count"] = std::move(trace_query_count);
    return result;
}

}  // namespace

void bind_batch(py::module_& alignment) {
    alignment.def(
        "align_transport_pairs",
        [](const Coordinates& coordinates, const CArray<std::int64_t>& offsets,
           const CArray<std::int64_t>& pairs, const py::dict& objective,
           const py::dict& initialization, const py::dict& options,
           int num_threads) {
            return score_transport_pairs(
                coordinates, offsets, pairs, objective, initialization, options,
                num_threads, false);
        },
        py::arg("coordinates"), py::arg("offsets"), py::arg("pairs"),
        py::arg("objective"), py::arg("initialization"), py::arg("options"),
        py::arg("num_threads") = 0);
    alignment.def(
        "align_transport_pairs_rmsd_tm",
        [](const Coordinates& coordinates, const CArray<std::int64_t>& offsets,
           const CArray<std::int64_t>& pairs, const py::dict& objective,
           const py::dict& initialization, const py::dict& options,
           int num_threads) {
            return score_transport_pairs(
                coordinates, offsets, pairs, objective, initialization, options,
                num_threads, true);
        },
        py::arg("coordinates"), py::arg("offsets"), py::arg("pairs"),
        py::arg("objective"), py::arg("initialization"), py::arg("options"),
        py::arg("num_threads") = 0);
    alignment.def(
        "search_rmsd_pairs",
        &search_rmsd_pairs,
        py::arg("coordinates"), py::arg("offsets"), py::arg("pairs"),
        py::arg("coverage"), py::arg("num_threads") = 0,
        py::arg("pca_seed_count") = 4,
        py::arg("cross_seed_beam_size") = 1,
        py::arg("relaxation_mask") = 0,
        py::arg("beam_size") = 1);
}

}  // namespace pocketregister_native
