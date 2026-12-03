#include "alignment_common.hpp"
#include "tm_alignment.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace pocketregister_native::detail {
namespace {

constexpr int max_closure_rounds = 32;
constexpr double closure_tolerance = 1e-8;

struct TMMetrics {
    double loss = infinity;
};

struct MatchedPair {
    std::uint32_t row;
    std::uint32_t column;
};

struct FixedScan {
    TMMetrics metrics;
    std::optional<FitMoments> moments;
};

TMMetrics metrics_with_scores(
    const Cloud& source, const Cloud& target, const RigidTransform& pose,
    std::span<const std::size_t> assignment,
    std::span<const MatchedPair> pairs, Loss loss, double mass,
    std::span<double> scores) {
    TMMetrics result{0};
    if (!pairs.empty()) {
        for (std::size_t index = 0; index < pairs.size(); ++index) {
            const MatchedPair pair = pairs[index];
            const double squared = squared_distance(
                transform(pose, source[pair.row]), target[pair.column]);
            if (!std::isfinite(squared)) {
                throw std::overflow_error(
                    "TM four-PCA closure distance is out of range");
            }
            result.loss += mass * loss.cost(squared);
            const double score = loss.score(squared);
            if (!scores.empty()) {
                scores[index] = score;
            }
        }
    } else {
        for (std::size_t row = 0; row < source.size(); ++row) {
            const double squared = squared_distance(
                transform(pose, source[row]), target[assignment[row]]);
            if (!std::isfinite(squared)) {
                throw std::overflow_error(
                    "TM four-PCA closure distance is out of range");
            }
            result.loss += mass * loss.cost(squared);
            const double score = loss.score(squared);
            if (!scores.empty()) {
                scores[row] = score;
            }
        }
    }
    if (!std::isfinite(result.loss)) {
        throw std::overflow_error(
            "TM four-PCA closure score is out of range");
    }
    return result;
}

FixedScan fixed_scan_transformed(
    const Cloud& source, const Cloud& target,
    const std::vector<Vec3>& transformed,
    std::span<const std::size_t> assignment,
    std::span<const MatchedPair> pairs, Loss loss, double mass,
    bool collect_moments,
    std::vector<MatchedPair>* collected_pairs = nullptr,
    std::size_t expected_pair_count = 0) {
    FixedScan result{TMMetrics{0}, std::nullopt};
    FitMoments moments;
    if (!pairs.empty()) {
        for (const MatchedPair pair : pairs) {
            const double squared = squared_distance(
                transformed[pair.row], target[pair.column]);
            result.metrics.loss += mass * loss.cost(squared);
            const double score = loss.score(squared);
            if (collect_moments) {
                moments.add(
                    source[pair.row], target[pair.column],
                    mass * score * score);
            }
        }
    } else if (collected_pairs) {
        collected_pairs->clear();
        collected_pairs->reserve(expected_pair_count);
        for (std::size_t row = 0; row < source.size(); ++row) {
            const std::size_t column = assignment[row];
            if (column == unmatched_index) {
                continue;
            }
            collected_pairs->push_back(MatchedPair{
                static_cast<std::uint32_t>(row),
                static_cast<std::uint32_t>(column)});
            const double squared = squared_distance(
                transformed[row], target[column]);
            result.metrics.loss += mass * loss.cost(squared);
            const double score = loss.score(squared);
            if (collect_moments) {
                moments.add(source[row], target[column], mass * score * score);
            }
        }
        if (collected_pairs->size() != expected_pair_count) {
            throw std::logic_error(
                "TM assignment cardinality differs from requested coverage");
        }
    } else {
        for (std::size_t row = 0; row < source.size(); ++row) {
            const double squared = squared_distance(
                transformed[row], target[assignment[row]]);
            result.metrics.loss += mass * loss.cost(squared);
            const double score = loss.score(squared);
            if (collect_moments) {
                moments.add(
                    source[row], target[assignment[row]],
                    mass * score * score);
            }
        }
    }
    if (!std::isfinite(result.metrics.loss)) {
        throw std::overflow_error(
            "TM four-PCA closure score is out of range");
    }
    if (collect_moments) {
        result.moments = moments;
    }
    return result;
}

struct MMResult {
    RigidTransform pose;
    TMMetrics metrics;
};

MMResult refine_fixed_assignment(
    const Cloud& source, const Cloud& target, const RigidTransform& start,
    std::span<const std::size_t> assignment,
    std::span<const MatchedPair> pairs, Loss loss, double mass,
    int max_iterations, double tolerance, FixedScan initial) {
    MMResult current{start, initial.metrics};
    std::optional<FitMoments> moments = std::move(initial.moments);
    std::vector<double> candidate_scores;
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        if (!moments) {
            break;
        }
        const auto candidate_pose = moments->fit(current.pose.rotation);
        if (!candidate_pose || *candidate_pose == current.pose) {
            break;
        }
        const bool may_continue = iteration + 1 < max_iterations;
        if (may_continue && candidate_scores.empty()) {
            candidate_scores.resize(
                pairs.empty() ? source.size() : pairs.size());
        }
        const TMMetrics candidate = metrics_with_scores(
            source, target, *candidate_pose, assignment, pairs, loss, mass,
            may_continue ? std::span<double>(candidate_scores)
                         : std::span<double>{});
        if (candidate.loss > current.metrics.loss) {
            break;
        }
        const double improvement = current.metrics.loss - candidate.loss;
        current.pose = *candidate_pose;
        current.metrics = candidate;
        if (improvement <= tolerance) {
            break;
        }
        if (!may_continue) {
            break;
        }
        FitMoments next_moments;
        if (!pairs.empty()) {
            for (std::size_t index = 0; index < pairs.size(); ++index) {
                const MatchedPair pair = pairs[index];
                const double score = candidate_scores[index];
                next_moments.add(
                    source[pair.row], target[pair.column],
                    mass * score * score);
            }
        } else {
            for (std::size_t row = 0; row < source.size(); ++row) {
                const double score = candidate_scores[row];
                next_moments.add(
                    source[row], target[assignment[row]],
                    mass * score * score);
            }
        }
        moments = next_moments;
    }
    return current;
}

struct ClosureState {
    RigidTransform pose;
    std::optional<std::size_t> previous_assignment_id;
    int rounds = 0;
    bool converged = false;
    std::optional<std::vector<std::size_t>> cached_assignment;
    std::optional<std::vector<MatchedPair>> cached_pairs;
    std::optional<FixedScan> cached_scan;
};

}  // namespace

AlignmentRun align_tm_prepared(
    const PreparedCloud& x, const PreparedCloud& y,
    std::size_t matched_count,
    const Objective& objective, const AlignmentOptions& options) {
    const auto start = AlignmentClock::now();
    validate_objective(objective);
    if (objective.kind != ObjectiveKind::tm) {
        throw std::invalid_argument(
            "TM alignment requires objective='tm'");
    }
    const std::size_t source_count = x.points.size();
    const std::size_t target_count = y.points.size();
    if (options.tm_mm_iterations < 0 || options.mm_tolerance < 0 ||
        !std::isfinite(options.mm_tolerance)) {
        throw std::invalid_argument(
            "invalid TM four-PCA closure configuration");
    }
    if (matched_count == 0 || matched_count > source_count) {
        throw std::invalid_argument(
            "TM alignment matched count must be in [1, source count]");
    }
    const bool partial = matched_count < source_count;
    const double mass = 1.0 / static_cast<double>(matched_count);

    if (source_count == 0 || target_count == 0) {
        throw std::invalid_argument(
            "alignment requires at least one point in each cloud");
    }
    if (source_count > target_count) {
        throw std::invalid_argument(
            "alignment requires source count not to exceed target count");
    }
    if (y.axes[0].size() != target_count) {
        throw std::invalid_argument(
            "TM alignment requires prepared target coordinate axes");
    }
    const Loss loss = Loss::tm(*objective.d0);
    AlignmentRun result;
    if (source_count == 1) {
        result.best.assignment = {0};
        result.best.tm_score = 1;
        result.best.transform.translation = to_vec3(y.points[0]);
        restore_translation(result.best.transform, x.mean, y.mean);
        result.total_ns = alignment_ns(start);
        return result;
    }

    const auto rotations = proper_sign_pca_rotations(x, y);
    if (!rotations) {
        throw std::runtime_error("TM four-PCA closure: pca_degenerate");
    }
    MatchWorkspace workspace;
    PairGrid grid(workspace, source_count, target_count);
    auto& solver = workspace.assignment;
    std::unordered_map<std::vector<std::size_t>, std::size_t, AssignmentHash>
        assignments;
    assignments.reserve(32);
    const auto identify = [&](const std::vector<std::size_t>& assignment) {
        const auto [entry, inserted] = assignments.try_emplace(
            assignment, assignments.size());
        static_cast<void>(inserted);
        return entry->second;
    };

    FeasibleAlignment best{{}, {}, infinity};

    for (const Mat3& rotation : *rotations) {
        ClosureState state{
            RigidTransform{rotation, {}},
            std::nullopt,
            0,
            false,
            std::nullopt,
            std::nullopt,
            std::nullopt,
        };
        while (!state.converged && state.rounds < max_closure_rounds) {
            std::optional<FeasibleAlignment> query;
            std::vector<MatchedPair> query_pairs;
            std::optional<FixedScan> query_scan;
            if (state.cached_assignment) {
                query = FeasibleAlignment{
                    state.pose,
                    std::move(*state.cached_assignment),
                    state.cached_scan->metrics.loss,
                };
                query_pairs = std::move(*state.cached_pairs);
                query_scan = std::move(*state.cached_scan);
                state.cached_assignment.reset();
                state.cached_pairs.reset();
                state.cached_scan.reset();
            } else {
                query = solve_assignment_at_transform(
                    x.points, y.axes, state.pose, loss, grid, solver, false,
                    true, matched_count);
                if (!query) {
                    throw std::overflow_error(
                        "TM four-PCA closure assignment is out of range");
                }
                static_cast<void>(identify(query->assignment));
                query_scan = fixed_scan_transformed(
                    x.points, y.points, grid.transformed,
                    query->assignment, query_pairs, loss, mass,
                    options.tm_mm_iterations > 0,
                    partial ? &query_pairs : nullptr, matched_count);
            }
            const MMResult fitted = refine_fixed_assignment(
                x.points, y.points, query->transform,
                query->assignment, query_pairs, loss, mass,
                options.tm_mm_iterations, options.mm_tolerance,
                std::move(*query_scan));
            const auto closed = solve_assignment_at_transform(
                x.points, y.axes, fitted.pose, loss, grid, solver, true,
                false, matched_count);
            if (!closed) {
                throw std::overflow_error(
                    "TM four-PCA closure reassignment is out of range");
            }
            const std::size_t closed_assignment_id =
                identify(closed->assignment);
            const bool same_assignment =
                state.previous_assignment_id == closed_assignment_id;
            std::vector<MatchedPair> closed_pairs;
            FixedScan closed_scan = fixed_scan_transformed(
                x.points, y.points, grid.transformed, closed->assignment,
                closed_pairs, loss, mass,
                options.tm_mm_iterations > 0 && !same_assignment,
                partial ? &closed_pairs : nullptr, matched_count);
            const TMMetrics closed_metrics = closed_scan.metrics;

            if (closed_metrics.loss < best.loss) {
                best = FeasibleAlignment{
                    fitted.pose, closed->assignment, closed_metrics.loss};
            }
            result.steps += 2;

            const double improvement = query->loss - closed_metrics.loss;
            state.previous_assignment_id = closed_assignment_id;
            state.pose = fitted.pose;
            ++state.rounds;
            state.converged = same_assignment ||
                improvement <= closure_tolerance;
            if (!state.converged) {
                state.cached_assignment = std::move(closed->assignment);
                state.cached_pairs = std::move(closed_pairs);
                state.cached_scan = std::move(closed_scan);
            }
        }
    }

    result.unique_assignments = assignments.size();
    finish_alignment(result.best, std::move(best), x, y, loss);
    result.total_ns = alignment_ns(start);
    return result;
}

AlignmentRun align_tm(
    const float* source, std::size_t source_count,
    const float* target, std::size_t target_count,
    std::size_t matched_count,
    const Objective& objective, const AlignmentOptions& options) {
    const auto start = AlignmentClock::now();
    AlignmentProblem problem = prepare_alignment_problem(
        source, source_count, target, target_count);
    prepare_pca_axes(problem.source);
    prepare_pca_axes(problem.target);
    AlignmentRun result = align_tm_prepared(
        problem.source, problem.target, matched_count, objective, options);
    result.total_ns = alignment_ns(start);
    return result;
}

}  // namespace pocketregister_native::detail
