#include "alignment.hpp"
#include "alignment_search.hpp"
#include "batch_bindings.hpp"
#include "binding_support.hpp"
#include "bindings.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace pocketregister_native {
namespace py = pybind11;
namespace binding_detail {

std::pair<std::size_t, std::size_t> pair_shape(
    const Coordinates& source, const Coordinates& target) {
    if (source.ndim() != 2 || target.ndim() != 2 ||
        source.shape(1) != 3 || target.shape(1) != 3) {
        throw std::invalid_argument("alignment coordinates must have shape (N, 3)");
    }
    return {
        static_cast<std::size_t>(source.shape(0)),
        static_cast<std::size_t>(target.shape(0))};
}

std::size_t pair_size(const Coordinates& source, const Coordinates& target) {
    const auto [source_count, target_count] = pair_shape(source, target);
    if (source_count != target_count) {
        throw std::invalid_argument("alignment requires equal point counts");
    }
    return source_count;
}

Objective read_objective(const py::dict& options) {
    Objective config;
    const auto kind = options["kind"].cast<std::string>();
    if (kind == "tm") {
        config.kind = ObjectiveKind::tm;
    } else if (kind != "rmsd") {
        throw std::invalid_argument("kind must be 'rmsd' or 'tm'");
    }
    config.d0 = options["d0"].cast<std::optional<double>>();
    return config;
}

Initialization read_initialization(const py::dict& options) {
    Initialization initialization;
    const auto method = options["method"].cast<std::string>();
    if (method == "gw") {
        initialization.method = InitializationMethod::gw;
    } else if (method != "profile") {
        throw std::invalid_argument("method must be 'profile' or 'gw'");
    }
    initialization.profile_quantiles = options["profile_quantiles"].cast<int>();
    initialization.gw_iterations = options["gw_iterations"].cast<int>();
    return initialization;
}

TransportRefinement read_soft_refinement(const py::dict& options) {
    TransportRefinement config;
    config.epsilon = options["epsilon"].cast<double>();
    config.transform_iterations = options["transform_iterations"].cast<int>();
    config.sinkhorn_iterations = options["sinkhorn_iterations"].cast<int>();
    config.marginal_tolerance = options["marginal_tolerance"].cast<double>();
    config.transform_tolerance = options["transform_tolerance"].cast<double>();
    return config;
}

TransportOptions read_transport_options(const py::dict& options) {
    TransportOptions config;
    config.refinement = read_soft_refinement(options);
    config.anneal_scale = options["anneal_scale"].cast<bool>();
    config.closure_iterations = options["closure_iterations"].cast<int>();
    config.loss_tolerance = options["loss_tolerance"].cast<double>();
    const auto stages = options["tm_schedule"].cast<std::string>();
    if (stages == "skip_final") {
        config.tm_schedule = TMTransportSchedule::skip_final;
    } else if (stages == "rmsd_only") {
        config.tm_schedule = TMTransportSchedule::rmsd_only;
    } else if (stages != "full") {
        throw std::invalid_argument("tm_schedule must be 'full', 'skip_final', or 'rmsd_only'");
    }
    return config;
}

SearchOptions read_search_options(const py::dict& search) {
    SearchOptions config;
    config.tm_mm_iterations = search["tm_mm_iterations"].cast<int>();
    config.mm_tolerance = search["mm_tolerance"].cast<double>();
    return config;
}

const char* stop_name(StopReason reason) {
    switch (reason) {
        case StopReason::converged: return "converged";
        case StopReason::budget: return "budget";
        case StopReason::numerical_failure: return "numerical_failure";
    }
    throw std::logic_error("unknown alignment stop reason");
}

py::dict to_python(const Alignment& result) {
    py::array_t<double> rotation({py::ssize_t{3}, py::ssize_t{3}});
    py::array_t<double> translation(3);
    py::array_t<py::ssize_t> assignment(static_cast<py::ssize_t>(result.assignment.size()));
    for (py::ssize_t row = 0; row < 3; ++row) {
        std::copy(result.transform.rotation[row].begin(), result.transform.rotation[row].end(),
                  rotation.mutable_data(row));
    }
    std::copy(result.transform.translation.begin(), result.transform.translation.end(),
              translation.mutable_data());
    for (std::size_t row = 0; row < result.assignment.size(); ++row) {
        assignment.mutable_data()[row] = result.assignment[row] == unmatched_index
            ? py::ssize_t{-1}
            : static_cast<py::ssize_t>(result.assignment[row]);
    }

    py::list stages;
    for (const TransportStage& stage : result.transport_stages) {
        py::dict values;
        values["scale"] = stage.scale;
        values["iterations"] = stage.iterations;
        values["sinkhorn_iterations"] = stage.sinkhorn_iterations;
        values["marginal_error"] = py::cast(stage.marginal_error);
        values["loss"] = py::cast(stage.loss);
        values["stop"] = stop_name(stage.stop);
        stages.append(values);
    }

    py::dict values;
    py::dict transform;
    transform["rotation"] = std::move(rotation);
    transform["translation"] = std::move(translation);
    values["transform"] = std::move(transform);
    values["assignment"] = std::move(assignment);
    values["rmsd"] = result.rmsd;
    values["tm_score"] = py::cast(result.tm_score);
    values["loss"] = result.loss;
    values["transport_stages"] = std::move(stages);
    values["closure_iterations"] = result.closure_iterations;
    return values;
}

py::dict to_python(const AlignmentSearch& result) {
    py::list trace;
    for (const auto& step : result.queries) {
        trace.append(py::make_tuple(step.source, step.priority, step.transform_key,
                                   step.assignment_id, step.new_assignment,
                                   step.rmsd, step.best_rmsd,
                                   step.query_loss, step.fitted_loss,
                                   step.query_tm_score, step.fitted_tm_score, step.best_tm_score,
                                   step.elapsed_ns));
    }
    py::dict values;
    values["best"] = to_python(result.best);
    values["assignment_queries"] = result.queries.size();
    values["initialization_assignment_calls"] = result.initialization_assignment_calls;
    values["unique_assignments"] = result.unique_assignments;
    values["global_query_count"] = result.global_query_count;
    values["heap_query_count"] = result.heap_query_count;
    values["profile_query_count"] = result.profile_query_count;
    values["initialization_ns"] = result.initialization_ns;
    values["profile_feature_ns"] = result.profile_feature_ns;
    values["profile_cost_ns"] = result.profile_cost_ns;
    values["profile_solve_ns"] = result.profile_solve_ns;
    values["profile_fit_ns"] = result.profile_fit_ns;
    values["assignment_ns"] = result.assignment_ns;
    values["assignment_cost_ns"] = result.assignment_cost_ns;
    values["assignment_solve_ns"] = result.assignment_solve_ns;
    values["assignment_score_ns"] = result.assignment_score_ns;
    values["proposal_ns"] = result.proposal_ns;
    values["proposal_priority_ns"] = result.proposal_priority_ns;
    values["proposal_relaxation_ns"] = result.proposal_relaxation_ns;
    values["annealed_candidate_count"] = result.annealed_candidate_count;
    values["annealed_duplicate_count"] = result.annealed_duplicate_count;
    values["annealing_ns"] = result.annealing_ns;
    values["total_ns"] = result.total_ns;
    values["stop"] = result.stop;
    values["queries"] = std::move(trace);
    return values;
}

py::dict to_python(const RMSDSearchResult& result) {
    py::list basins(static_cast<py::ssize_t>(result.basins.size()));
    for (std::size_t index = 0; index < result.basins.size(); ++index) {
        const auto& basin = result.basins[index];
        py::dict values;
        values["index"] = basin.index;
        values["queries"] = basin.queries;
        values["unique_assignments"] = basin.unique_assignments;
        values["repeated_assignment_id"] = basin.repeated_assignment_id;
        values["best_loss"] = basin.best_loss;
        values["best_rmsd"] = basin.best_rmsd;
        basins[static_cast<py::ssize_t>(index)] = std::move(values);
    }

    py::list steps(static_cast<py::ssize_t>(result.steps.size()));
    for (std::size_t index = 0; index < result.steps.size(); ++index) {
        const auto& step = result.steps[index];
        steps[static_cast<py::ssize_t>(index)] = py::make_tuple(
            step.basin, step.iteration, step.rotation_key, step.assignment_id,
            step.rotation_cache_hit, step.assignment_cache_hit,
            step.repeated_assignment, step.query_loss, step.fitted_loss,
            step.query_rmsd, step.fitted_rmsd);
    }

    py::list relaxation_trace(
        static_cast<py::ssize_t>(result.relaxation_trace.size()));
    for (std::size_t index = 0;
         index < result.relaxation_trace.size(); ++index) {
        const auto& candidate = result.relaxation_trace[index];
        py::dict values;
        values["pca"] = candidate.pca;
        values["round"] = candidate.round;
        values["parent_assignment_id"] = candidate.parent_assignment_id;
        values["source"] = candidate.source;
        values["resolution"] = candidate.resolution;
        values["rotation_key"] = candidate.rotation_key;
        values["assignment_id"] = candidate.assignment_id;
        values["query_loss"] = candidate.query_loss;
        values["fitted_loss"] = candidate.fitted_loss;
        values["accepted"] = candidate.accepted;
        relaxation_trace[static_cast<py::ssize_t>(index)] = std::move(values);
    }

    py::dict values;
    values["best"] = to_python(result.best);
    values["best_pca"] = result.best_pca;
    values["best_stage"] = result.best_stage;
    values["best_source"] = result.best_source;
    values["pca_candidates"] = result.pca_candidates;
    values["cross_seed_beam_size"] = result.cross_seed_beam_size;
    values["cross_seed_screening_queries"] =
        result.cross_seed_screening_queries;
    values["profile_seed"] = result.profile_seed;
    values["profile_feature_ns"] = result.profile_feature_ns;
    values["profile_cost_ns"] = result.profile_cost_ns;
    values["profile_solve_ns"] = result.profile_solve_ns;
    values["profile_fit_ns"] = result.profile_fit_ns;
    values["relaxation_beam_size"] = result.relaxation_beam_size;
    values["relaxation_rounds"] = result.relaxation_rounds;
    values["relaxation_expanded_states"] = result.relaxation_expanded_states;
    values["relaxation_candidates"] = result.relaxation_candidates;
    values["relaxation_dual_certificates"] = result.relaxation_dual_certificates;
    values["relaxation_row_bijections"] = result.relaxation_row_bijections;
    values["relaxation_column_bijections"] = result.relaxation_column_bijections;
    values["relaxation_lsap_solves"] = result.relaxation_lsap_solves;
    values["relaxation_accepted"] = result.relaxation_accepted;
    values["unique_rotations"] = result.unique_rotations;
    values["unique_assignments"] = result.unique_assignments;
    values["total_ns"] = result.total_ns;
    values["basins"] = std::move(basins);
    values["steps"] = std::move(steps);
    values["relaxation_trace"] = std::move(relaxation_trace);
    return values;
}

LandscapeOptions read_landscape_options(const py::dict& options) {
    LandscapeOptions config;
    config.temperature = options["temperature"].cast<double>();
    config.optimum_tolerance = options["optimum_tolerance"].cast<std::optional<double>>();
    config.free_energy_tolerance = options["free_energy_tolerance"].cast<std::optional<double>>();
    config.max_center_solves = options["max_center_solves"].cast<int>();
    config.max_splits = options["max_splits"].cast<int>();
    config.fair_interval = options["fair_interval"].cast<int>();
    config.split_gap_scale = options["split_gap_scale"].cast<double>();
    config.sublevel_energy = options["sublevel_energy"].cast<std::optional<double>>();
    config.minimum_mass = options["minimum_mass"].cast<double>();
    config.max_mode_refinements = options["max_mode_refinements"].cast<int>();
    config.refinement_iterations = options["refinement_iterations"].cast<int>();
    config.refinement_tolerance = options["refinement_tolerance"].cast<double>();
    return config;
}

py::dict to_python(const LandscapeCertificate& result) {
    py::list modes;
    for (const auto& mode : result.modes) {
        py::dict values;
        values["mass"] = py::make_tuple(mode.mass[0], mode.mass[1]);
        values["alignment"] = mode.alignment ? py::object(to_python(*mode.alignment)) : py::none();
        modes.append(std::move(values));
    }
    py::dict values;
    values["best"] = to_python(result.best);
    values["energy"] = py::make_tuple(result.energy[0], result.energy[1]);
    values["score"] = py::make_tuple(result.score[0], result.score[1]);
    values["free_energy"] = py::make_tuple(result.free_energy[0], result.free_energy[1]);
    values["optimum_tolerance_met"] = py::cast(result.optimum_tolerance_met);
    values["free_energy_met"] = py::cast(result.free_energy_met);
    values["center_solves"] = result.center_solves;
    values["cheap_centers"] = result.cheap_centers;
    values["splits"] = result.splits;
    values["fair_splits"] = result.fair_splits;
    values["ambiguous_leaves"] = result.ambiguous_leaves;
    values["modes"] = std::move(modes);
    return values;
}


}  // namespace binding_detail

void bind(py::module_& module) {
    using namespace binding_detail;
    auto alignment = module.def_submodule("alignment");
    alignment.def(
        "align_transport",
        [](const Coordinates& source, const Coordinates& target,
           const py::dict& objective_values, const py::dict& initialization_values,
           const py::dict& option_values) {
            const auto count = pair_size(source, target);
            const Objective objective = read_objective(objective_values);
            const Initialization initialization = read_initialization(initialization_values);
            const TransportOptions options = read_transport_options(option_values);
            const double* source_data = source.data();
            const double* target_data = target.data();
            Alignment result;
            {
                py::gil_scoped_release release;
                result = align_transport(
                    source_data, target_data, count, objective, initialization, options);
            }
            return to_python(result);
        },
        py::arg("source"), py::arg("target"), py::arg("objective"),
        py::arg("initialization"), py::arg("options"));
    alignment.def(
        "search",
        [](const Coordinates& source, const Coordinates& target,
           const py::dict& objective_values, const py::dict& initialization_values,
           const py::dict& option_values, std::size_t matched_count) {
            const auto [source_count, target_count] = pair_shape(source, target);
            const Objective objective = read_objective(objective_values);
            const Initialization initialization = read_initialization(initialization_values);
            const SearchOptions options = read_search_options(option_values);
            const double* source_data = source.data();
            const double* target_data = target.data();
            AlignmentSearch result;
            {
                py::gil_scoped_release release;
                result = detail::search_alignments(
                    source_data, source_count, target_data, target_count,
                    matched_count, objective,
                    initialization, options);
            }
            return to_python(result);
        },
        py::arg("source"), py::arg("target"), py::arg("objective"),
        py::arg("initialization"), py::arg("options"),
        py::arg("matched_count"));
    alignment.def(
        "search_rmsd",
        [](const Coordinates& source, const Coordinates& target,
           std::size_t matched_count, std::uint32_t relaxation_mask,
           std::size_t beam_size,
           bool profile_seed, std::size_t pca_seed_count,
           std::size_t cross_seed_beam_size) {
            const auto [source_count, target_count] = pair_shape(source, target);
            const double* source_data = source.data();
            const double* target_data = target.data();
            RMSDSearchResult result;
            {
                py::gil_scoped_release release;
                result = search_rmsd(
                    source_data, source_count, target_data, target_count,
                    matched_count,
                    relaxation_mask, beam_size,
                    profile_seed, pca_seed_count, cross_seed_beam_size);
            }
            return to_python(result);
        },
        py::arg("source"), py::arg("target"), py::arg("matched_count"),
        py::arg("relaxation_mask") = 0, py::arg("beam_size") = 1,
        py::arg("profile_seed") = false, py::arg("pca_seed_count") = 4,
        py::arg("cross_seed_beam_size") = 4);
    alignment.def(
        "certify_landscape",
        [](const Coordinates& source, const Coordinates& target,
           const py::dict& objective_values, const py::dict& option_values) {
            const auto count = pair_size(source, target);
            const Objective objective = read_objective(objective_values);
            const LandscapeOptions options = read_landscape_options(option_values);
            const double* source_data = source.data();
            const double* target_data = target.data();
            LandscapeCertificate result;
            {
                py::gil_scoped_release release;
                result = certify_landscape(
                    source_data, target_data, count, objective, options);
            }
            return to_python(result);
        },
        py::arg("source"), py::arg("target"), py::arg("objective"), py::arg("options"));
    bind_batch(alignment);
}

}  // namespace pocketregister_native
