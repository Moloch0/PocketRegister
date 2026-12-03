#pragma once

#include "cloud.hpp"

#include <span>
#include <stdexcept>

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

std::optional<FeasibleAlignment> solve_assignment_at_transform(
    const Cloud& source, const Axes& target,
    const RigidTransform& pose, Loss loss,
    PairGrid& grid, LinearAssignment& solver,
    bool reuse_column_potentials = false,
    bool compute_assignment_loss = true,
    std::size_t matched_count = 0);

double rmsd_loss_at_transform(
    const Cloud& source, const Cloud& target,
    const RigidTransform& pose,
    const std::vector<std::size_t>& assignment,
    std::size_t matched_count);

void finish_alignment(
    Alignment& result, FeasibleAlignment alignment,
    const PreparedCloud& source, const PreparedCloud& target,
    Loss loss);

}  // namespace pocketregister_native::detail
