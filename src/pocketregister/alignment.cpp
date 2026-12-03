#include "alignment.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace pocketregister_native::detail {

std::optional<FeasibleAlignment> solve_assignment_at_transform(
    const Cloud& source, const Axes& target,
    const RigidTransform& pose, Loss loss,
    PairGrid& grid, LinearAssignment& solver,
    bool reuse_column_potentials,
    bool compute_assignment_loss,
    std::size_t matched_count) {
    const std::size_t cardinality = matched_count == 0
        ? source.size() : matched_count;
    const bool reuse_assignment_potentials =
        reuse_column_potentials &&
        solver.column_potentials().size() == target[0].size();
    const AssignmentGridUpdate update = grid.update_assignment(
        source, target, pose, loss, solver.column_potentials(),
        reuse_assignment_potentials);
    if (!update.valid) {
        return std::nullopt;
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

    double cost = 0;
    if (compute_assignment_loss) {
        cost = mean_assignment_cost(
            grid.costs, target[0].size(), assignment, cardinality);
        if (!std::isfinite(cost)) {
            return std::nullopt;
        }
    }
    return FeasibleAlignment{pose, std::move(assignment), cost};
}

double rmsd_loss_at_transform(
    const Cloud& source, const Cloud& target,
    const RigidTransform& pose,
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

void finish_alignment(
    Alignment& result, FeasibleAlignment alignment,
    const PreparedCloud& source, const PreparedCloud& target,
    Loss loss) {
    result.transform = alignment.transform;
    result.assignment = std::move(alignment.assignment);
    double mean_squared = 0;
    double mean_tm = 0;
    const auto count = static_cast<double>(
        assignment_cardinality(result.assignment));
    for (std::size_t row = 0; row < source.points.size(); ++row) {
        if (result.assignment[row] == unmatched_index) {
            continue;
        }
        const auto moved = transform(result.transform, source.points[row]);
        const auto& matched = target.points[result.assignment[row]];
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
    restore_translation(result.transform, source.mean, target.mean);
}

}  // namespace pocketregister_native::detail
