#include "alignment_search_common.hpp"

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
    double mean_squared = infinity;
    double score = 0;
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
    TMMetrics result{0, 0, 0};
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
            result.mean_squared += mass * squared;
            const double score = loss.score(squared);
            result.score += mass * score;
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
            result.mean_squared += mass * squared;
            const double score = loss.score(squared);
            result.score += mass * score;
            if (!scores.empty()) {
                scores[row] = score;
            }
        }
    }
    if (!std::isfinite(result.loss) || !std::isfinite(result.mean_squared) ||
        !std::isfinite(result.score)) {
        throw std::overflow_error(
            "TM four-PCA closure score is out of range");
    }
    return result;
}

FixedScan fixed_scan_transformed(
    const Cloud& source, const Cloud& target, const Cloud& transformed,
    std::span<const std::size_t> assignment,
    std::span<const MatchedPair> pairs, Loss loss, double mass,
    bool collect_moments,
    std::vector<MatchedPair>* collected_pairs = nullptr,
    std::size_t expected_pair_count = 0) {
    FixedScan result{TMMetrics{0, 0, 0}, std::nullopt};
    FitMoments moments;
    if (!pairs.empty()) {
        for (const MatchedPair pair : pairs) {
            const double squared = squared_distance(
                transformed[pair.row], target[pair.column]);
            result.metrics.loss += mass * loss.cost(squared);
            result.metrics.mean_squared += mass * squared;
            const double score = loss.score(squared);
            result.metrics.score += mass * score;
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
            result.metrics.mean_squared += mass * squared;
            const double score = loss.score(squared);
            result.metrics.score += mass * score;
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
            result.metrics.mean_squared += mass * squared;
            const double score = loss.score(squared);
            result.metrics.score += mass * score;
            if (collect_moments) {
                moments.add(
                    source[row], target[assignment[row]],
                    mass * score * score);
            }
        }
    }
    if (!std::isfinite(result.metrics.loss) ||
        !std::isfinite(result.metrics.mean_squared) ||
        !std::isfinite(result.metrics.score)) {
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
    int iterations = 0;
};

MMResult refine_fixed_assignment(
    const Cloud& source, const Cloud& target, const RigidTransform& start,
    std::span<const std::size_t> assignment,
    std::span<const MatchedPair> pairs, Loss loss, double mass,
    int max_iterations, double tolerance, FixedScan initial) {
    MMResult current{start, initial.metrics, 0};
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
        ++current.iterations;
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
    std::optional<std::size_t> cached_assignment_id;
    std::optional<FixedScan> cached_scan;
};

struct AssignmentIdentity {
    std::size_t id = 0;
    bool inserted = false;
};

}  // namespace

AlignmentSearch search_tm_alignments(
    const double* source, std::size_t source_count,
    const double* target, std::size_t target_count,
    std::size_t matched_count,
    const Objective& objective, const SearchOptions& options) {
    const auto start = SearchClock::now();
    if (options.tm_mm_iterations < 0 || options.mm_tolerance < 0 ||
        !std::isfinite(options.mm_tolerance)) {
        throw std::invalid_argument(
            "invalid TM four-PCA closure configuration");
    }
    if (matched_count == 0 || matched_count > source_count) {
        throw std::invalid_argument(
            "TM search matched count must be in [1, source count]");
    }
    const bool partial = matched_count < source_count;
    const double mass = 1.0 / static_cast<double>(matched_count);

    SearchProblem problem = prepare_search_problem(
        source, source_count, target, target_count);
    auto& x = problem.source;
    auto& y = problem.target;
    const Loss loss = Loss::tm(*objective.d0);
    AlignmentSearch result;
    result.queries.reserve(64);
    if (source_count == 1) {
        result.best.assignment = {0};
        result.best.tm_score = 1;
        result.best.transform.translation = y.points[0];
        restore_translation(result.best.transform, x.mean, y.mean);
        result.stop = "singleton";
        result.initialization_ns = result.total_ns = search_ns(start);
        return result;
    }

    const auto rotations = proper_sign_pca_rotations(x.points, y.points);
    if (!rotations) {
        throw std::runtime_error("TM four-PCA closure: pca_degenerate");
    }
    result.initialization_ns = search_ns(start);
    result.initialization_assignment_calls = rotations->size();

    MatchWorkspace workspace;
    PairGrid grid(workspace, source_count, target_count);
    auto& solver = workspace.assignment;
    std::unordered_map<std::vector<std::size_t>, std::size_t, AssignmentHash>
        assignments;
    assignments.reserve(32);
    const auto identify = [&](const std::vector<std::size_t>& assignment) {
        const auto [entry, inserted] = assignments.try_emplace(
            assignment, assignments.size());
        return AssignmentIdentity{entry->second, inserted};
    };

    FeasibleAlignment best{{}, {}, infinity};
    TMMetrics best_metrics;
    int best_rounds = 0;
    bool closure_limit_reached = false;

    for (const Mat3& rotation : *rotations) {
        ClosureState state{
            RigidTransform{rotation, {}},
            std::nullopt,
            0,
            false,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
        };
        while (!state.converged && state.rounds < max_closure_rounds) {
            std::optional<FeasibleAlignment> query;
            std::vector<MatchedPair> query_pairs;
            std::optional<FixedScan> query_scan;
            AssignmentIdentity query_identity;
            if (state.cached_assignment) {
                query = FeasibleAlignment{
                    state.pose,
                    std::move(*state.cached_assignment),
                    state.cached_scan->metrics.loss,
                };
                query_identity = AssignmentIdentity{
                    *state.cached_assignment_id, false};
                query_pairs = std::move(*state.cached_pairs);
                query_scan = std::move(*state.cached_scan);
                state.cached_assignment.reset();
                state.cached_pairs.reset();
                state.cached_assignment_id.reset();
                state.cached_scan.reset();
            } else {
                const auto assignment_start = SearchClock::now();
                query = solve_assignment_at_transform(
                    x.points, y.axes, state.pose, loss, grid, solver, false,
                    &result.assignment_cost_ns,
                    &result.assignment_solve_ns,
                    &result.assignment_score_ns, true, matched_count);
                result.assignment_ns += search_ns(assignment_start);
                if (!query) {
                    throw std::overflow_error(
                        "TM four-PCA closure assignment is out of range");
                }
                query_identity = identify(query->assignment);
                query_scan = fixed_scan_transformed(
                    x.points, y.points, grid.transformed,
                    query->assignment, query_pairs, loss, mass,
                    options.tm_mm_iterations > 0,
                    partial ? &query_pairs : nullptr, matched_count);
            }
            const TMMetrics query_metrics = query_scan->metrics;

            const auto mm_start = SearchClock::now();
            const MMResult fitted = refine_fixed_assignment(
                x.points, y.points, query->transform,
                query->assignment, query_pairs, loss, mass,
                options.tm_mm_iterations, options.mm_tolerance,
                std::move(*query_scan));
            result.proposal_relaxation_ns += search_ns(mm_start);

            const auto closure_start = SearchClock::now();
            const auto closed = solve_assignment_at_transform(
                x.points, y.axes, fitted.pose, loss, grid, solver, true,
                &result.assignment_cost_ns,
                &result.assignment_solve_ns,
                &result.assignment_score_ns, false, matched_count);
            result.assignment_ns += search_ns(closure_start);
            if (!closed) {
                throw std::overflow_error(
                    "TM four-PCA closure reassignment is out of range");
            }
            const AssignmentIdentity closed_identity = identify(closed->assignment);
            const bool same_assignment =
                state.previous_assignment_id == closed_identity.id;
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
                best_metrics = closed_metrics;
                best_rounds = state.rounds + 1;
            }

            const double trace_best_rmsd = std::sqrt(best_metrics.mean_squared);
            result.queries.push_back(AssignmentQuery{
                transform_key(state.pose),
                "pca_query",
                std::nullopt,
                query_identity.id,
                query_identity.inserted,
                std::sqrt(fitted.metrics.mean_squared),
                trace_best_rmsd,
                query_metrics.loss,
                fitted.metrics.loss,
                query_metrics.score,
                fitted.metrics.score,
                best_metrics.score,
                search_ns(start),
            });
            result.queries.push_back(AssignmentQuery{
                transform_key(fitted.pose),
                "pca_close",
                std::nullopt,
                closed_identity.id,
                closed_identity.inserted,
                std::sqrt(closed_metrics.mean_squared),
                trace_best_rmsd,
                closed_metrics.loss,
                closed_metrics.loss,
                closed_metrics.score,
                closed_metrics.score,
                best_metrics.score,
                search_ns(start),
            });

            const double improvement = query->loss - closed_metrics.loss;
            state.previous_assignment_id = closed_identity.id;
            state.pose = fitted.pose;
            ++state.rounds;
            state.converged = same_assignment ||
                improvement <= closure_tolerance;
            if (!state.converged) {
                state.cached_assignment = std::move(closed->assignment);
                state.cached_pairs = std::move(closed_pairs);
                state.cached_assignment_id = closed_identity.id;
                state.cached_scan = std::move(closed_scan);
            }
        }
        closure_limit_reached |= !state.converged;
    }

    result.unique_assignments = assignments.size();
    result.best.closure_iterations = best_rounds;
    finish_alignment(result.best, std::move(best), x, y, loss);
    result.stop = closure_limit_reached ? "closure_limit" : "converged";
    result.total_ns = search_ns(start);
    return result;
}

AlignmentSearch search_alignments(
    const double* source, std::size_t source_count,
    const double* target, std::size_t target_count,
    std::size_t matched_count,
    const Objective& objective, const Initialization& initialization,
    const SearchOptions& options) {
    validate_objective(objective);
    static_cast<void>(initialization);
    if (objective.kind != ObjectiveKind::tm) {
        throw std::invalid_argument(
            "RMSD search uses the dedicated search_rmsd interface");
    }
    return search_tm_alignments(
        source, source_count, target, target_count, matched_count,
        objective, options);
}

}  // namespace pocketregister_native::detail
