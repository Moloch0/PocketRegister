#pragma once

#include "cost_buffer.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace pocketregister_native {

struct AssignmentRowMinimum {
    double value;
    std::size_t column;
};

class LinearAssignment {
public:
    std::vector<std::size_t> solve(
        const CostBuffer& costs, std::size_t count,
        bool reuse_column_potentials = false);
    std::vector<std::size_t> solve(
        const CostBuffer& costs, std::size_t row_count,
        std::size_t column_count,
        bool reuse_column_potentials = false);
    std::vector<std::size_t> solve(
        const CostBuffer& costs, std::size_t row_count,
        std::size_t column_count, std::size_t matched_count,
        bool reuse_column_potentials = false);
    std::vector<std::size_t> solve(
        const CostBuffer& costs, std::size_t count,
        bool reuse_column_potentials,
        std::span<const AssignmentRowMinimum> row_minima);
    std::vector<std::size_t> solve(
        const CostBuffer& costs, std::size_t row_count,
        std::size_t column_count, bool reuse_column_potentials,
        std::span<const AssignmentRowMinimum> row_minima);
    std::vector<std::size_t> solve(
        const CostBuffer& costs, std::size_t row_count,
        std::size_t column_count, std::size_t matched_count,
        bool reuse_column_potentials,
        std::span<const AssignmentRowMinimum> row_minima);
    std::vector<std::size_t> solve_seeded(
        const CostBuffer& costs,
        std::span<const std::size_t> assignment,
        std::span<const double> columns,
        std::span<const AssignmentRowMinimum> row_minima = {});

    std::span<const double> column_potentials() const {
        const std::span<const double> values(column_potential_);
        return values.empty() ? values : values.subspan(1);
    }

private:
    using Index = std::uint32_t;

    template <bool initialized>
    std::vector<std::size_t> solve_impl(
        const CostBuffer& costs, std::size_t row_count,
        std::size_t column_count, std::size_t matched_count,
        bool reuse_column_potentials,
        std::span<const std::size_t> preferred,
        std::span<const AssignmentRowMinimum> row_minima = {});

    Index next_settled_epoch();

    std::vector<Index> unmatched_;
    std::vector<Index> row_minimum_column_;
    std::vector<double> row_potential_;
    std::vector<double> column_potential_;
    std::vector<double> slack_;
    std::vector<Index> column_row_;
    std::vector<Index> previous_column_;
    std::vector<Index> remaining_;
    std::vector<Index> matched_columns_;
    std::vector<Index> visited_;
    std::vector<Index> settled_;
    Index settled_epoch_ = 0;
    std::vector<double> partial_row_distance_;
    std::vector<Index> partial_best_free_row_;
    std::vector<double> partial_best_free_cost_;
    std::vector<double> reverse_full_column_potential_;
    bool full_column_potentials_valid_ = false;
};

}  // namespace pocketregister_native
