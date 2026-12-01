#pragma once

#include "cloud.hpp"

#include <stdexcept>
#include <span>
#include <utility>

namespace pocketregister_native::detail {

struct FeasibleAlignment {
    RigidTransform transform;
    std::vector<std::size_t> assignment;
    double loss;
};

inline double mean_assignment_cost(
    const CostBuffer& costs, std::size_t column_count,
    std::span<const std::size_t> assignment,
    std::size_t cardinality = 0) {
    double cost = 0;
    const double count = static_cast<double>(
        cardinality == 0 ? assignment_cardinality(assignment) : cardinality);
    if (count == 0) {
        throw std::invalid_argument(
            "alignment assignment requires at least one matched pair");
    }
    for (std::size_t row = 0; row < assignment.size(); ++row) {
        if (assignment[row] != unmatched_index) {
            cost += costs[row * column_count + assignment[row]] / count;
        }
    }
    return cost;
}

void validate_soft_refinement(const TransportRefinement& config);
void validate_transport(
    const Objective& objective, const Initialization& initialization,
    const TransportOptions& options);
std::vector<double> transport_scales(
    const Objective& objective, const TransportOptions& options);
void refine_transport_transform(
    const Cloud& source, const Axes& target,
    const TransportRefinement& refinement,
    PairGrid& grid, Sinkhorn& sinkhorn, RigidTransform& pose,
    std::vector<TransportStage>& stages, bool reuse_rmsd_stage,
    const std::vector<double>& scales, double loss_tolerance);
std::optional<FeasibleAlignment> solve_assignment_at_transform(
    const Cloud& source, const Axes& target, const RigidTransform& pose, Loss loss,
    PairGrid& grid, LinearAssignment& solver,
    bool reuse_column_potentials = false,
    std::int64_t* cost_ns = nullptr, std::int64_t* solve_ns = nullptr,
    std::int64_t* score_ns = nullptr,
    bool compute_assignment_loss = true,
    std::size_t matched_count = 0);
std::optional<FeasibleAlignment> solve_seeded_assignment_at_transform(
    const Cloud& source, const Axes& target, const RigidTransform& pose, Loss loss,
    PairGrid& grid, LinearAssignment& solver,
    std::span<const std::size_t> seed_assignment,
    std::span<const double> seed_columns,
    std::span<const AssignmentRowMinimum> row_minima,
    std::int64_t* cost_ns = nullptr, std::int64_t* solve_ns = nullptr,
    std::int64_t* score_ns = nullptr);
int close_alignment(
    const PreparedCloud& source, const PreparedCloud& target,
    int max_iterations, double loss_tolerance, Loss loss,
    PairGrid& grid, LinearAssignment& solver, FeasibleAlignment& alignment);
double rmsd_loss_at_transform(
    const Cloud& source, const Cloud& target, const RigidTransform& pose,
    const std::vector<std::size_t>& assignment,
    std::size_t matched_count);
void finish_alignment(
    Alignment& result, FeasibleAlignment alignment, const PreparedCloud& source,
    const PreparedCloud& target, Loss loss);

Alignment align_prepared_transport(
    const PreparedCloud& source, const PreparedCloud& target,
    const Objective& objective, const Initialization& initialization,
    const TransportOptions& options, MatchWorkspace& workspace);
std::pair<Alignment, Alignment> align_prepared_transport_rmsd_tm(
    const PreparedCloud& source, const PreparedCloud& target,
    const Objective& tm_objective, const Initialization& initialization,
    const TransportOptions& options, MatchWorkspace& workspace);
Alignment align_transport(
    const double* source, const double* target, std::size_t count,
    const Objective& objective, const Initialization& initialization,
    const TransportOptions& options);

}  // namespace pocketregister_native::detail
