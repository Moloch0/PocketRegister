#include "alignment.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace pocketregister_native {
namespace detail {

std::vector<double> transport_scales(
    const Objective& objective, const TransportOptions& options) {
    if (objective.kind == ObjectiveKind::rmsd) {
        return {infinity};
    }
    const double d0 = *objective.d0;
    if (!options.anneal_scale) {
        return {d0};
    }
    switch (options.tm_schedule) {
        case TMTransportSchedule::full: return {infinity, 4 * d0, 2 * d0, d0};
        case TMTransportSchedule::skip_final: return {infinity, 4 * d0, 2 * d0};
        case TMTransportSchedule::rmsd_only: return {infinity};
    }
    throw std::logic_error("unknown TM soft schedule");
}

void validate_soft_refinement(const TransportRefinement& config) {
    if (!positive_finite(config.epsilon) || config.transform_iterations <= 0 ||
        config.sinkhorn_iterations <= 0) {
        throw std::invalid_argument("invalid alignment soft-refinement configuration");
    }
    for (double tolerance : {config.marginal_tolerance, config.transform_tolerance}) {
        if (tolerance < 0 || !std::isfinite(tolerance)) {
            throw std::invalid_argument(
                "alignment soft-refinement tolerances must be finite and nonnegative");
        }
    }
}

void validate_transport_impl(
    const Objective& objective, const Initialization& initialization,
    const TransportOptions& options) {
    validate_objective(objective);
    validate_soft_refinement(options.refinement);
    if (initialization.profile_quantiles <= 0 || initialization.gw_iterations < 0) {
        throw std::invalid_argument("invalid alignment initialization budget");
    }
    if (options.closure_iterations < 0) {
        throw std::invalid_argument("closure_iterations must be nonnegative");
    }
    if (options.loss_tolerance < 0 || !std::isfinite(options.loss_tolerance)) {
        throw std::invalid_argument("loss tolerance must be finite and nonnegative");
    }
    if (options.tm_schedule != TMTransportSchedule::full &&
        (objective.kind != ObjectiveKind::tm || !options.anneal_scale)) {
        throw std::invalid_argument(
            "a shortened TM schedule requires annealed TM refinement");
    }
    for (double scale : transport_scales(objective, options)) {
        if (scale != infinity && !positive_finite(scale * scale)) {
            throw std::invalid_argument("TM annealing scale is out of range");
        }
    }
}

void refine_transport_transform(const Cloud& source, const Axes& target,
                 const TransportRefinement& soft_config,
                 PairGrid& grid, Sinkhorn& sinkhorn, RigidTransform& pose, std::vector<TransportStage>& stages,
                 bool reuse_rmsd_stage, const std::vector<double>& scales,
                 double loss_tolerance) {
    const std::size_t count = source.size();
    sinkhorn.resize(count);
    for (double scale : scales) {
        if (reuse_rmsd_stage && scale == infinity) {
            continue;
        }
        TransportStage& stage = stages.emplace_back(TransportStage{scale});
        const Loss loss = scale == infinity
            ? Loss::rmsd()
            : Loss::tm(scale);
        sinkhorn.reset();
        for (int iteration = 0; iteration < soft_config.transform_iterations; ++iteration) {
            if (!grid.update(source, target, pose, loss)) {
                stage.stop = StopReason::numerical_failure;
                return;
            }
            const auto transport = sinkhorn.solve(grid.costs, soft_config);
            stage.sinkhorn_iterations += static_cast<std::size_t>(transport.iterations);
            stage.marginal_error = transport.marginal_error;
            if (!transport.marginal_error) {
                stage.stop = StopReason::numerical_failure;
                return;
            }

            FitMoments moments;
            double entropy_term = 0;
            for (std::size_t row = 0; row < count; ++row) {
                const double* costs = grid.costs.data() + row * count;
                if (sinkhorn.scaled()) {
                    const auto kernel = sinkhorn.scaled_row(row);
                    add_fit_row_from_scaled_plan(
                        moments, source[row], grid.transformed[row], target, loss,
                        kernel, costs, entropy_term);
                } else {
                    const double* plan = sinkhorn.materialize_log_row(row, costs, entropy_term);
                    add_fit_row_from_log_plan(
                        moments, source[row], grid.transformed[row], target, loss, plan);
                }
            }
            const auto candidate = moments.fit(pose.rotation);
            if (!candidate) {
                stage.stop = StopReason::numerical_failure;
                return;
            }

            double displacement = 0;
            double candidate_cost = 0;
            grid.cached_transform.reset();
            for (std::size_t row = 0; row < count; ++row) {
                const Vec3 moved = transform(*candidate, source[row]);
                displacement += squared_distance(moved, grid.transformed[row]) / static_cast<double>(count);
                double* costs = grid.costs.data() + row * count;
                bool valid;
                if (sinkhorn.scaled()) {
                    const auto plan = sinkhorn.scaled_row(row);
                    valid = evaluate_costs_with_scaled_plan(
                        moved, target, loss, costs, candidate_cost, plan);
                } else {
                    valid = evaluate_costs_with_log_plan(
                        moved, target, loss, costs, candidate_cost,
                        sinkhorn.log_plan_row(row));
                }
                if (!valid) {
                    stage.stop = StopReason::numerical_failure;
                    return;
                }
                grid.transformed[row] = moved;
            }
            const double objective = candidate_cost + entropy_term;
            if (!std::isfinite(objective) || !std::isfinite(displacement)) {
                stage.stop = StopReason::numerical_failure;
                return;
            }
            const bool converged = stage.loss &&
                std::abs(*stage.loss - objective) <= loss_tolerance &&
                *stage.marginal_error <= soft_config.marginal_tolerance &&
                std::sqrt(displacement) <= soft_config.transform_tolerance;
            pose = *candidate;
            grid.remember(pose, loss);
            stage.loss = objective;
            ++stage.iterations;
            if (converged) {
                stage.stop = StopReason::converged;
                break;
            }
        }
    }
}

std::optional<FeasibleAlignment> solve_assignment_at_transform(
    const Cloud& source, const Axes& target, const RigidTransform& pose, Loss loss, PairGrid& grid,
    LinearAssignment& solver, bool reuse_column_potentials,
    std::int64_t* cost_ns, std::int64_t* solve_ns,
    std::int64_t* score_ns, bool compute_assignment_loss,
    std::size_t matched_count) {
    const std::size_t cardinality = matched_count == 0
        ? source.size() : matched_count;
    const bool reuse_assignment_potentials =
        reuse_column_potentials &&
        solver.column_potentials().size() == target[0].size();
    std::chrono::steady_clock::time_point cost_start;
    if (cost_ns) {
        cost_start = std::chrono::steady_clock::now();
    }
    const AssignmentGridUpdate update = grid.update_assignment(
        source, target, pose, loss, solver.column_potentials(),
        reuse_assignment_potentials);
    if (!update.valid) {
        return std::nullopt;
    }
    if (cost_ns) {
        *cost_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - cost_start).count();
    }
    std::chrono::steady_clock::time_point solve_start;
    if (solve_ns) {
        solve_start = std::chrono::steady_clock::now();
    }
    std::span<const AssignmentRowMinimum> row_minima;
    if (reuse_assignment_potentials) {
        if (update.rebuilt) {
            row_minima = grid.reduced_row_minima;
        }
    } else if (grid.raw_row_minima_valid) {
        row_minima = grid.raw_row_minima;
    }
    auto assignment = solver.solve(
        grid.costs, source.size(), target[0].size(), cardinality,
        reuse_assignment_potentials, row_minima);
    if (solve_ns) {
        *solve_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - solve_start).count();
    }
    double cost = 0;
    if (compute_assignment_loss) {
        std::chrono::steady_clock::time_point score_start;
        if (score_ns) {
            score_start = std::chrono::steady_clock::now();
        }
        cost = mean_assignment_cost(
            grid.costs, target[0].size(), assignment, cardinality);
        if (!std::isfinite(cost)) {
            return std::nullopt;
        }
        if (score_ns) {
            *score_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - score_start).count();
        }
    }
    return FeasibleAlignment{pose, std::move(assignment), cost};
}

std::optional<FeasibleAlignment> solve_seeded_assignment_at_transform(
    const Cloud& source, const Axes& target, const RigidTransform& pose, Loss loss, PairGrid& grid,
    LinearAssignment& solver, std::span<const std::size_t> seed_assignment,
    std::span<const double> seed_columns, std::span<const AssignmentRowMinimum> row_minima,
    std::int64_t* cost_ns, std::int64_t* solve_ns,
    std::int64_t* score_ns) {
    std::chrono::steady_clock::time_point cost_start;
    if (cost_ns) {
        cost_start = std::chrono::steady_clock::now();
    }
    if (!grid.update(source, target, pose, loss)) {
        return std::nullopt;
    }
    if (cost_ns) {
        *cost_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - cost_start).count();
    }
    std::chrono::steady_clock::time_point solve_start;
    if (solve_ns) {
        solve_start = std::chrono::steady_clock::now();
    }
    auto assignment = solver.solve_seeded(grid.costs, seed_assignment, seed_columns, row_minima);
    if (solve_ns) {
        *solve_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - solve_start).count();
    }
    std::chrono::steady_clock::time_point score_start;
    if (score_ns) {
        score_start = std::chrono::steady_clock::now();
    }
    const double cost = mean_assignment_cost(
        grid.costs, target[0].size(), assignment);
    if (!std::isfinite(cost)) {
        return std::nullopt;
    }
    if (score_ns) {
        *score_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - score_start).count();
    }
    return FeasibleAlignment{pose, std::move(assignment), cost};
}

int close_alignment(const PreparedCloud& x, const PreparedCloud& y,
                int max_iterations, double loss_tolerance,
                Loss loss, PairGrid& grid, LinearAssignment& solver, FeasibleAlignment& alignment) {
    int accepted = 0;
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        const auto candidate_pose = fixed_assignment_moments(
            x.points, y.points, alignment.assignment, alignment.transform, loss)
            .fit(alignment.transform.rotation);
        if (!candidate_pose) {
            break;
        }
        if (candidate_pose->rotation == alignment.transform.rotation &&
            candidate_pose->translation == alignment.transform.translation) {
            break;
        }
        auto candidate = solve_assignment_at_transform(x.points, y.axes, *candidate_pose, loss, grid, solver, true);
        if (!candidate || candidate->loss > alignment.loss) {
            break;
        }
        const double improvement = alignment.loss - candidate->loss;
        alignment = std::move(*candidate);
        ++accepted;
        if (improvement <= loss_tolerance) {
            break;
        }
    }
    return accepted;
}

double rmsd_loss_at_transform(const Cloud& source, const Cloud& target, const RigidTransform& pose,
                         const std::vector<std::size_t>& assignment,
                         std::size_t matched_count) {
    double loss = 0;
    const double count = static_cast<double>(matched_count);
    for (std::size_t row = 0; row < source.size(); ++row) {
        if (assignment[row] == unmatched_index) {
            continue;
        }
        const double squared = squared_distance(
            transform(pose, source[row]), target[assignment[row]]);
        loss += squared / count;
    }
    if (!std::isfinite(loss)) {
        throw std::overflow_error("alignment RMSD is out of range");
    }
    return loss;
}

void finish_alignment(Alignment& result, FeasibleAlignment alignment, const PreparedCloud& x,
                      const PreparedCloud& y, Loss loss) {
    result.transform = alignment.transform;
    result.assignment = std::move(alignment.assignment);
    double mean_squared = 0;
    double mean_tm = 0;
    const auto count = static_cast<double>(
        assignment_cardinality(result.assignment));
    for (std::size_t row = 0; row < x.points.size(); ++row) {
        if (result.assignment[row] == unmatched_index) {
            continue;
        }
        const auto moved = transform(result.transform, x.points[row]);
        const auto& matched = y.points[result.assignment[row]];
        const double squared = squared_distance(moved, matched);
        mean_squared += squared / count;
        if (!loss.is_rmsd()) {
            mean_tm += loss.score(squared) / count;
        }
    }
    if (!std::isfinite(mean_squared)) {
        throw std::overflow_error("alignment RMSD is out of range");
    }
    result.rmsd = std::sqrt(mean_squared);
    result.loss = alignment.loss;
    if (!loss.is_rmsd()) {
        result.tm_score = std::clamp(mean_tm, 0.0, 1.0);
    }
    restore_translation(result.transform, x.mean, y.mean);
}

void validate_transport(
    const Objective& objective, const Initialization& initialization,
    const TransportOptions& options) {
    validate_transport_impl(objective, initialization, options);
}

PreparedCloud prepare_cloud(const double* coordinates, std::size_t count,
                            const Initialization& initialization) {
    if (count == 0) {
        throw std::invalid_argument("alignment requires at least one point in each cloud");
    }
    if (count > std::vector<double>().max_size() / count) {
        throw std::length_error("alignment point count is too large for dense matching");
    }
    PreparedCloud cloud = center(coordinates, count);
    if (count > 1) {
        prepare_axes(cloud);
        cloud.profiles = profiles(cloud, initialization.profile_quantiles);
    }
    return cloud;
}

namespace {

struct SharedPrefix {
    RigidTransform seed;
    RigidTransform rmsd_transform;
    std::optional<TransportStage> rmsd_stage;
};

Alignment solve_prepared_transport(
    const PreparedCloud& x, const PreparedCloud& y,
    const Objective& objective, const Initialization& initialization,
    const TransportOptions& options, MatchWorkspace& workspace, SharedPrefix* shared) {
    const std::size_t count = x.points.size();
    const Loss final_loss = objective.kind == ObjectiveKind::rmsd
        ? Loss::rmsd()
        : Loss::tm(*objective.d0);
    Alignment result;
    if (count == 1) {
        result.assignment = {0};
        if (objective.kind == ObjectiveKind::tm) {
            result.tm_score = 1;
        }
        restore_translation(result.transform, x.mean, y.mean);
        return result;
    }

    PairGrid grid(workspace, count);
    const bool reuse_seed = shared && objective.kind == ObjectiveKind::tm;
    const RigidTransform seed = reuse_seed
        ? shared->seed : initial_transform(x, y, initialization, workspace);
    if (shared && !reuse_seed) {
        shared->seed = seed;
    }
    auto alignment = solve_assignment_at_transform(x.points, y.axes, seed, final_loss, grid, workspace.assignment);
    RigidTransform pose = seed;
    const bool reuse_stage = reuse_seed && options.anneal_scale && shared->rmsd_stage.has_value();
    if (reuse_stage) {
        pose = shared->rmsd_transform;
        result.transport_stages.push_back(*shared->rmsd_stage);
    }
    const auto scales = transport_scales(objective, options);
    if (!reuse_stage || (options.tm_schedule != TMTransportSchedule::rmsd_only &&
                        shared->rmsd_stage->stop != StopReason::numerical_failure)) {
        refine_transport_transform(x.points, y.axes, options.refinement, grid,
                         workspace.sinkhorn, pose, result.transport_stages, reuse_stage,
                         scales, options.loss_tolerance);
    }
    if (shared && !reuse_seed) {
        shared->rmsd_transform = pose;
        shared->rmsd_stage = result.transport_stages.front();
    }
    if (pose.rotation != seed.rotation || pose.translation != seed.translation) {
        auto refined = solve_assignment_at_transform(x.points, y.axes, pose, final_loss, grid, workspace.assignment);
        if (refined && (!alignment || refined->loss < alignment->loss)) {
            alignment = std::move(refined);
        }
    }
    if (!alignment) {
        throw std::overflow_error("alignment closed alignment loss is out of range");
    }
    result.closure_iterations = close_alignment(
        x, y, options.closure_iterations, options.loss_tolerance,
        final_loss, grid, workspace.assignment, *alignment);

    finish_alignment(result, std::move(*alignment), x, y, final_loss);
    return result;
}

}  // namespace

Alignment align_prepared_transport(
    const PreparedCloud& x, const PreparedCloud& y,
    const Objective& objective, const Initialization& initialization,
    const TransportOptions& options, MatchWorkspace& workspace) {
    return solve_prepared_transport(
        x, y, objective, initialization, options, workspace, nullptr);
}

std::pair<Alignment, Alignment> align_prepared_transport_rmsd_tm(
    const PreparedCloud& x, const PreparedCloud& y,
    const Objective& tm_objective, const Initialization& initialization,
    const TransportOptions& options, MatchWorkspace& workspace) {
    const Objective rmsd_objective{};
    TransportOptions rmsd_options = options;
    rmsd_options.tm_schedule = TMTransportSchedule::full;
    SharedPrefix shared;
    auto rmsd = solve_prepared_transport(
        x, y, rmsd_objective, initialization, rmsd_options, workspace, &shared);
    auto tm = solve_prepared_transport(
        x, y, tm_objective, initialization, options, workspace, &shared);
    return {std::move(rmsd), std::move(tm)};
}

Alignment align_transport(
    const double* source, const double* target, std::size_t count,
    const Objective& objective, const Initialization& initialization,
    const TransportOptions& options) {
    validate_transport(objective, initialization, options);
    auto x = prepare_cloud(source, count, initialization);
    auto y = prepare_cloud(target, count, initialization);
    MatchWorkspace workspace;
    return align_prepared_transport(x, y, objective, initialization, options, workspace);
}

}  // namespace detail
}  // namespace pocketregister_native

