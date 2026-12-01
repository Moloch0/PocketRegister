#include "assignment.hpp"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
#include <immintrin.h>
#endif

namespace pocketregister_native {
namespace {

struct PartialColumn {
    double distance;
    std::uint32_t column;
    std::size_t index;
    bool terminal;
};

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
struct ShortestColumn {
    double distance;
    std::uint32_t column;
    std::size_t index;
};

__attribute__((target("avx512f,avx512dq,avx512vl")))
ShortestColumn update_slack_avx512(
    const double* row_costs, const double* column_potential,
    double* slack, std::uint32_t* previous_column,
    const std::uint32_t* settled, const std::uint32_t* column_row,
    std::size_t column_count, double distance, double potential,
    std::uint32_t column, std::uint32_t settled_epoch) {
    double shortest = std::numeric_limits<double>::infinity();
    std::uint32_t next_column = 0;
    const __m512d distance_vector = _mm512_set1_pd(distance);
    const __m512d potential_vector = _mm512_set1_pd(potential);
    const __m256i predecessor = _mm256_set1_epi32(
        static_cast<std::int32_t>(column));
    const __m256i settled_epoch_vector = _mm256_set1_epi32(
        static_cast<std::int32_t>(settled_epoch));
    std::size_t index = 0;
    for (; index + 8 <= column_count; index += 8) {
        const std::uint32_t first = static_cast<std::uint32_t>(index + 1);
        const __m256i settled_lanes = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(settled + first));
        const __mmask8 active = _mm256_cmp_epi32_mask(
            settled_lanes, settled_epoch_vector, _MM_CMPINT_NE);
        if (active == 0) {
            continue;
        }
        const __m512d costs = _mm512_loadu_pd(row_costs + index);
        const __m512d columns = _mm512_loadu_pd(
            column_potential + first);
        const __m512d reduced = _mm512_sub_pd(
            _mm512_sub_pd(costs, potential_vector), columns);
        const __m512d arrival = _mm512_add_pd(distance_vector, reduced);
        const __m512d old_slack = _mm512_loadu_pd(slack + first);
        const __mmask8 lower = active & _mm512_cmp_pd_mask(
            arrival, old_slack, _CMP_LT_OQ);
        const __m512d gaps = _mm512_mask_mov_pd(
            old_slack, lower, arrival);
        _mm512_mask_storeu_pd(slack + first, lower, arrival);
        _mm256_mask_storeu_epi32(previous_column + first, lower, predecessor);

        alignas(64) double gap_lanes[8];
        _mm512_store_pd(gap_lanes, gaps);
        for (std::size_t lane = 0; lane < 8; ++lane) {
            if ((active & (1U << lane)) == 0) {
                continue;
            }
            const std::uint32_t candidate = first + lane;
            const double gap = gap_lanes[lane];
            if (gap < shortest || (gap == shortest &&
                (column_row[candidate] == 0
                    ? column_row[next_column] != 0 || candidate < next_column
                    : column_row[next_column] != 0 && candidate < next_column))) {
                shortest = gap;
                next_column = candidate;
            }
        }
    }
    for (; index < column_count; ++index) {
        const std::uint32_t candidate = static_cast<std::uint32_t>(index + 1);
        if (settled[candidate] == settled_epoch) {
            continue;
        }
        const double reduced = row_costs[candidate - 1] - potential -
            column_potential[candidate];
        const double arrival = distance + reduced;
        if (arrival < slack[candidate]) {
            slack[candidate] = arrival;
            previous_column[candidate] = column;
        }
        const double gap = slack[candidate];
        if (gap < shortest || (gap == shortest &&
            (column_row[candidate] == 0
                ? column_row[next_column] != 0 || candidate < next_column
                : column_row[next_column] != 0 && candidate < next_column))) {
            shortest = gap;
            next_column = candidate;
        }
    }
    return {shortest, next_column, 0};
}

// Reverse cardinality search has the same dense hot loop as the full
// augmenting path, but its predecessor is a matched column and roundoff in a
// feasible reduced cost is clamped to zero. Scan every column contiguously and
// mask settled or free columns while fusing relaxation with next-node selection.
__attribute__((target("avx512f,avx512dq,avx512vl")))
ShortestColumn update_reverse_slack_avx512(
    const double* row_costs, const double* row_potential,
    const double* column_potential, double* slack,
    std::uint32_t* previous_column, const std::uint32_t* settled,
    const std::uint32_t* column_row, std::size_t column_count,
    double distance, std::uint32_t row,
    std::uint32_t predecessor, std::uint32_t settled_epoch) {
    double shortest = std::numeric_limits<double>::infinity();
    std::uint32_t next_column = 0;
    const __m512d distance_vector = _mm512_set1_pd(distance);
    const __m512d row_vector = _mm512_set1_pd(row_potential[row]);
    const __m512d zero = _mm512_setzero_pd();
    const __m256i predecessor_vector = _mm256_set1_epi32(
        static_cast<std::int32_t>(predecessor));
    const __m256i zero_indices = _mm256_setzero_si256();
    const __m256i settled_epoch_vector = _mm256_set1_epi32(
        static_cast<std::int32_t>(settled_epoch));
    std::size_t index = 0;
    for (; index + 8 <= column_count; index += 8) {
        const std::uint32_t first = static_cast<std::uint32_t>(index + 1);
        const __m256i settled_lanes = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(settled + first));
        const __m256i row_lanes = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(column_row + first));
        const __mmask8 active = _mm256_cmp_epi32_mask(
            settled_lanes, settled_epoch_vector, _MM_CMPINT_NE) &
            _mm256_cmp_epi32_mask(row_lanes, zero_indices, _MM_CMPINT_NE);
        if (active == 0) {
            continue;
        }
        const __m512d costs = _mm512_loadu_pd(row_costs + index);
        const __m512d columns = _mm512_loadu_pd(
            column_potential + first);
        const __m512d raw_reduced = _mm512_sub_pd(
            _mm512_sub_pd(costs, row_vector), columns);
        // max(raw_reduced, 0) with zero as the second operand also matches
        // std::max(0.0, NaN): an invalid residue is treated as zero here just
        // as in the scalar implementation.
        const __m512d reduced = _mm512_max_pd(raw_reduced, zero);
        const __m512d arrival = _mm512_add_pd(distance_vector, reduced);
        const __m512d old_slack = _mm512_loadu_pd(slack + first);
        const __mmask8 lower = active & _mm512_cmp_pd_mask(
            arrival, old_slack, _CMP_LT_OQ);
        const __m512d gaps = _mm512_mask_mov_pd(
            old_slack, lower, arrival);
        _mm512_mask_storeu_pd(slack + first, lower, arrival);
        _mm256_mask_storeu_epi32(
            previous_column + first, lower, predecessor_vector);

        alignas(64) double gap_lanes[8];
        _mm512_store_pd(gap_lanes, gaps);
        for (std::size_t lane = 0; lane < 8; ++lane) {
            if ((active & (1U << lane)) == 0) {
                continue;
            }
            const std::uint32_t candidate = first + lane;
            const double gap = gap_lanes[lane];
            if (gap < shortest ||
                (gap == shortest &&
                 (next_column == 0 || candidate < next_column))) {
                shortest = gap;
                next_column = candidate;
            }
        }
    }
    for (; index < column_count; ++index) {
        const std::uint32_t candidate = static_cast<std::uint32_t>(index + 1);
        if (settled[candidate] == settled_epoch ||
            column_row[candidate] == 0) {
            continue;
        }
        double reduced = row_costs[candidate - 1] - row_potential[row] -
            column_potential[candidate];
        reduced = std::max(0.0, reduced);
        const double arrival = distance + reduced;
        if (arrival < slack[candidate]) {
            slack[candidate] = arrival;
            previous_column[candidate] = predecessor;
        }
        const double gap = slack[candidate];
        if (gap < shortest ||
            (gap == shortest &&
             (next_column == 0 || candidate < next_column))) {
            shortest = gap;
            next_column = candidate;
        }
    }
    return {shortest, next_column, 0};
}

// Relax one reached matched row and select the next Dijkstra column in the
// same pass. Free columns use their sink-adjusted terminal distance; matched
// columns use their ordinary label, with matched columns winning exact ties.
__attribute__((target("avx512f,avx512dq,avx512vl")))
PartialColumn relax_partial_slack_avx512(
    const double* row_costs, const double* column_potential,
    double* slack, std::uint32_t* previous_column,
    const std::uint32_t* settled, const std::uint32_t* column_row,
    std::size_t column_count, double distance, double potential,
    double sink_potential, std::uint32_t row,
    std::uint32_t settled_epoch) {
    double shortest = std::numeric_limits<double>::infinity();
    std::uint32_t next_column = 0;
    std::size_t next_index = 0;
    bool next_terminal = false;
    const __m512d distance_vector = _mm512_set1_pd(distance);
    const __m512d potential_vector = _mm512_set1_pd(potential);
    const __m256i predecessor = _mm256_set1_epi32(
        static_cast<std::int32_t>(row));
    const __m256i settled_epoch_vector = _mm256_set1_epi32(
        static_cast<std::int32_t>(settled_epoch));
    std::size_t index = 0;
    for (; index + 8 <= column_count; index += 8) {
        const std::uint32_t first = static_cast<std::uint32_t>(index + 1);
        const __m256i settled_lanes = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(settled + first));
        const __mmask8 active = _mm256_cmp_epi32_mask(
            settled_lanes, settled_epoch_vector, _MM_CMPINT_NE);
        if (active == 0) {
            continue;
        }
        const __m512d costs = _mm512_loadu_pd(row_costs + index);
        const __m512d columns = _mm512_loadu_pd(
            column_potential + first);
        const __m512d reduced = _mm512_sub_pd(
            _mm512_sub_pd(costs, potential_vector), columns);
        const __m512d arrival = _mm512_add_pd(distance_vector, reduced);
        const __m512d old_slack = _mm512_loadu_pd(slack + first);
        const __mmask8 lower = active & _mm512_cmp_pd_mask(
            arrival, old_slack, _CMP_LT_OQ);
        _mm512_mask_storeu_pd(slack + first, lower, arrival);
        _mm256_mask_storeu_epi32(previous_column + first, lower, predecessor);

        alignas(64) double gap_lanes[8];
        _mm512_store_pd(gap_lanes, _mm512_mask_mov_pd(
            old_slack, lower, arrival));
        for (std::size_t lane = 0; lane < 8; ++lane) {
            if ((active & (1U << lane)) == 0) {
                continue;
            }
            const std::uint32_t candidate = first + lane;
            const bool terminal = column_row[candidate] == 0;
            double key = gap_lanes[lane];
            if (terminal) {
                key += std::max(
                    0.0, column_potential[candidate] - sink_potential);
            }
            if (key < shortest || (key == shortest &&
                (next_column == 0 ||
                 (terminal != next_terminal
                      ? !terminal
                      : candidate < next_column)))) {
                shortest = key;
                next_column = candidate;
                next_index = 0;
                next_terminal = terminal;
            }
        }
    }
    for (; index < column_count; ++index) {
        const std::uint32_t column = static_cast<std::uint32_t>(index + 1);
        if (settled[column] == settled_epoch) {
            continue;
        }
        const double reduced = row_costs[column - 1] - potential -
            column_potential[column];
        const double arrival = distance + reduced;
        if (arrival < slack[column]) {
            slack[column] = arrival;
            previous_column[column] = row;
        }
        const bool terminal = column_row[column] == 0;
        double key = slack[column];
        if (terminal) {
            key += std::max(
                0.0, column_potential[column] - sink_potential);
        }
        if (key < shortest || (key == shortest &&
            (next_column == 0 ||
             (terminal != next_terminal
                  ? !terminal
                  : column < next_column)))) {
            shortest = key;
            next_column = column;
            next_index = 0;
            next_terminal = terminal;
        }
    }
    return {shortest, next_column, next_index, next_terminal};
}

// Track the first minimum independently in each lane. Reducing the four
// winning indices preserves the scalar first-column rule for ties.
template <bool reduced>
__attribute__((target("avx2")))
std::size_t row_minimum_avx2(const double* costs, const double* column_potential,
                             std::size_t count, double& minimum) {
    auto best_values = _mm256_set1_pd(std::numeric_limits<double>::infinity());
    auto best_indices = _mm256_set1_epi64x(static_cast<std::int64_t>(count));
    auto indices = _mm256_setr_epi64x(0, 1, 2, 3);
    const auto stride = _mm256_set1_epi64x(4);
    std::size_t col = 0;
    for (; count - col >= 4; col += 4) {
        auto values = _mm256_loadu_pd(costs + col);
        if constexpr (reduced) {
            values = _mm256_sub_pd(values, _mm256_loadu_pd(column_potential + col));
        }
        const auto lower = _mm256_cmp_pd(values, best_values, _CMP_LT_OQ);
        best_values = _mm256_blendv_pd(best_values, values, lower);
        best_indices = _mm256_castpd_si256(_mm256_blendv_pd(
            _mm256_castsi256_pd(best_indices), _mm256_castsi256_pd(indices), lower));
        indices = _mm256_add_epi64(indices, stride);
    }

    alignas(32) double values[4];
    alignas(32) std::int64_t winners[4];
    _mm256_store_pd(values, best_values);
    _mm256_store_si256(reinterpret_cast<__m256i*>(winners), best_indices);
    minimum = std::numeric_limits<double>::infinity();
    std::size_t winner = count;
    for (std::size_t lane = 0; lane < 4; ++lane) {
        const auto index = static_cast<std::size_t>(winners[lane]);
        if (values[lane] < minimum || (values[lane] == minimum && index < winner)) {
            minimum = values[lane];
            winner = index;
        }
    }
    for (; col < count; ++col) {
        double value = costs[col];
        if constexpr (reduced) {
            value -= column_potential[col];
        }
        if (value < minimum) {
            minimum = value;
            winner = col;
        }
    }
    return winner;
}
#endif

}  // namespace

LinearAssignment::Index LinearAssignment::next_settled_epoch() {
    ++settled_epoch_;
    if (settled_epoch_ == 0) {
        std::fill(settled_.begin(), settled_.end(), 0);
        settled_epoch_ = 1;
    }
    return settled_epoch_;
}

std::vector<std::size_t> LinearAssignment::solve(
    const CostBuffer& costs, std::size_t count, bool reuse_column_potentials) {
    return solve(costs, count, count, count, reuse_column_potentials);
}

std::vector<std::size_t> LinearAssignment::solve(
    const CostBuffer& costs, std::size_t row_count,
    std::size_t column_count, bool reuse_column_potentials) {
    return solve(
        costs, row_count, column_count, row_count,
        reuse_column_potentials);
}

std::vector<std::size_t> LinearAssignment::solve(
    const CostBuffer& costs, std::size_t row_count,
    std::size_t column_count, std::size_t matched_count,
    bool reuse_column_potentials) {
    return solve_impl<false>(
        costs, row_count, column_count, matched_count,
        reuse_column_potentials, {});
}

std::vector<std::size_t> LinearAssignment::solve(
    const CostBuffer& costs, std::size_t count,
    bool reuse_column_potentials,
    std::span<const AssignmentRowMinimum> row_minima) {
    return solve(
        costs, count, count, count, reuse_column_potentials, row_minima);
}

std::vector<std::size_t> LinearAssignment::solve(
    const CostBuffer& costs, std::size_t row_count,
    std::size_t column_count, bool reuse_column_potentials,
    std::span<const AssignmentRowMinimum> row_minima) {
    if (row_minima.empty()) {
        return solve(
            costs, row_count, column_count, reuse_column_potentials);
    }
    if (row_minima.size() != row_count) {
        throw std::invalid_argument(
            "alignment row minima have inconsistent dimensions");
    }
    return solve_impl<true>(
        costs, row_count, column_count, row_count,
        reuse_column_potentials, {}, row_minima);
}

std::vector<std::size_t> LinearAssignment::solve(
    const CostBuffer& costs, std::size_t row_count,
    std::size_t column_count, std::size_t matched_count,
    bool reuse_column_potentials,
    std::span<const AssignmentRowMinimum> row_minima) {
    if (row_minima.empty()) {
        return solve(
            costs, row_count, column_count, matched_count,
            reuse_column_potentials);
    }
    if (row_minima.size() != row_count) {
        throw std::invalid_argument(
            "alignment row minima have inconsistent dimensions");
    }
    return solve_impl<true>(
        costs, row_count, column_count, matched_count,
        reuse_column_potentials, {}, row_minima);
}

std::vector<std::size_t> LinearAssignment::solve_seeded(const CostBuffer& costs,
                                                       std::span<const std::size_t> assignment,
                                                       std::span<const double> columns,
                                                       std::span<const AssignmentRowMinimum> row_minima) {
    if (assignment.size() > columns.size()) {
        throw std::invalid_argument("alignment assignment seed has inconsistent dimensions");
    }
    if (columns.data() != column_potentials().data() || columns.size() != column_potentials().size()) {
        column_potential_.resize(columns.size() + 1);
        std::copy(columns.begin(), columns.end(), column_potential_.begin() + 1);
    }
    if (row_minima.empty()) {
        return solve_impl<false>(
            costs, assignment.size(), columns.size(), assignment.size(),
            true, assignment);
    }
    if (row_minima.size() != assignment.size()) {
        throw std::invalid_argument(
            "alignment row minima have inconsistent dimensions");
    }
    return solve_impl<true>(
        costs, assignment.size(), columns.size(), assignment.size(),
        true, assignment, row_minima);
}

template <bool initialized>
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
__attribute__((target_clones("avx2", "default")))
#endif
std::vector<std::size_t> LinearAssignment::solve_impl(
    const CostBuffer& costs, std::size_t row_count,
    std::size_t column_count, std::size_t matched_count,
    bool reuse_column_potentials,
    std::span<const std::size_t> preferred,
    std::span<const AssignmentRowMinimum> row_minima) {
    if (row_count > column_count) {
        throw std::invalid_argument(
            "alignment assignment requires rows not to exceed columns");
    }
    if (column_count > std::numeric_limits<Index>::max()) {
        throw std::length_error(
            "alignment point count exceeds internal assignment index range");
    }
    if (row_count != 0 &&
        (column_count > costs.size() / row_count)) {
        throw std::invalid_argument(
            "alignment cost matrix has inconsistent dimensions");
    }
    if (matched_count > row_count) {
        throw std::invalid_argument(
            "alignment matched count exceeds the assignment row count");
    }
    if (matched_count == 0) {
        column_potential_.assign(column_count + 1, 0);
        full_column_potentials_valid_ = false;
        return std::vector<std::size_t>(row_count, unmatched_index);
    }

    // For cardinalities close to a full row assignment, first use the much
    // stronger full Hungarian initialization below and then remove flow one
    // unit at a time through shortest paths in its residual network.  If M_q
    // is minimum-cost among q-matchings, a shortest residual sink-to-source
    // path turns it into a minimum-cost (q-1)-matching.  This is the reverse
    // direction of successive shortest augmenting paths and replaces K
    // multi-source augmentations by row_count-K decrementing paths.
    //
    // Keep the forward implementation for smaller cardinalities: there the
    // cost of constructing a full assignment would dominate the saving.
    if (matched_count < row_count &&
        row_count - matched_count < matched_count) {
        // A cardinality dual has source/sink bounds in addition to row and
        // column prices, so prices after reverse decrements are not by
        // themselves a valid full-LAP warm start.  Preserve the full dual
        // before decrementing and expose that dual to the next solve.  This
        // lets the existing full JV path retain its warm-start behavior while
        // the reverse search uses a private working copy.
        const bool reuse_full_potentials =
            reuse_column_potentials && full_column_potentials_valid_;
        auto assignment = reuse_full_potentials
            ? solve_impl<initialized>(
                  costs, row_count, column_count, row_count,
                  true, preferred, row_minima)
            : reuse_column_potentials
                ? solve_impl<false>(
                      costs, row_count, column_count, row_count,
                      false, {}, {})
                : solve_impl<initialized>(
                      costs, row_count, column_count, row_count,
                      false, preferred, row_minima);
        reverse_full_column_potential_ = column_potential_;

        const double infinity = std::numeric_limits<double>::infinity();
        slack_.resize(column_count + 1);
        previous_column_.resize(column_count + 1);
        remaining_.resize(column_count);
        settled_.resize(column_count + 1);
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
        const bool vector_reverse_slack = column_count >= 16 &&
            __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512dq") &&
            __builtin_cpu_supports("avx512vl");
#endif

        double sink_potential = -infinity;
        double source_potential = infinity;
        matched_columns_.clear();
        matched_columns_.reserve(row_count);
        for (std::size_t col = 1; col <= column_count; ++col) {
            const Index row = column_row_[col];
            if (row == 0) {
                continue;
            }
            sink_potential = std::max(
                sink_potential, column_potential_[col]);
            source_potential = std::min(
                source_potential, -row_potential_[row]);
            matched_columns_.push_back(static_cast<Index>(col));
        }

        for (std::size_t cardinality = row_count;
             cardinality > matched_count; --cardinality) {
            // The full solve and every previous decrement leave zero reduced
            // cost on matched edges:
            //
            //   cost(i,j) - row_potential(i) - column_potential(j) = 0.
            //
            // With residual node potentials P(row)=-u and P(column)=v,
            // every unmatched row-to-column edge has nonnegative reduced
            // cost, and every matched reverse edge has reduced cost zero.
            const std::size_t matched_columns = matched_columns_.size();
            std::copy(
                matched_columns_.begin(), matched_columns_.end(),
                remaining_.begin());
            for (const Index col : matched_columns_) {
                previous_column_[col] = 0;
            }
            if (matched_columns != cardinality ||
                !std::isfinite(sink_potential) ||
                !std::isfinite(source_potential)) {
                throw std::logic_error(
                    "alignment reverse cardinality state is inconsistent");
            }

            // The residual arc from the flow sink to a matched column has
            // raw cost zero and reduced cost P(sink)-P(column).
            for (const Index col : matched_columns_) {
                slack_[col] = std::max(
                    0.0, sink_potential - column_potential_[col]);
            }

            std::size_t pending = matched_columns;
            double decrement_distance = infinity;
            Index end_column = 0;
            double shortest = infinity;
            Index column = 0;
            std::size_t next_index = 0;
            Index settled_epoch = 0;
            for (std::size_t index = 0; index < pending; ++index) {
                const Index candidate = remaining_[index];
                const double distance = slack_[candidate];
                if (distance < shortest ||
                    (distance == shortest &&
                     (column == 0 || candidate < column))) {
                    shortest = distance;
                    column = candidate;
                    next_index = index;
                }
            }
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
            if (vector_reverse_slack) {
                settled_epoch = next_settled_epoch();
                settled_[column] = settled_epoch;
            }
#endif
            while (pending != 0) {
                if (column == 0 || !std::isfinite(shortest) ||
                    shortest > decrement_distance) {
                    break;
                }

                --pending;
                remaining_[next_index] = remaining_[pending];
                const Index row = column_row_[column];

                // The matched row can terminate the residual path through
                // its zero-cost reverse source arc.
                const double terminal = shortest + std::max(
                    0.0, -row_potential_[row] - source_potential);
                if (terminal < decrement_distance ||
                    (terminal == decrement_distance &&
                     (end_column == 0 || column < end_column))) {
                    decrement_distance = terminal;
                    end_column = column;
                }

                // Traverse the zero-cost reverse matched edge column->row,
                // then every forward unmatched edge row->candidate column.
                const double* row_costs =
                    costs.data() + (row - 1) * column_count;
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
                if (vector_reverse_slack) {
                    const ShortestColumn next = update_reverse_slack_avx512(
                        row_costs, row_potential_.data(),
                        column_potential_.data(), slack_.data(),
                        previous_column_.data(), settled_.data(),
                        column_row_.data(), column_count,
                        shortest, row, column, settled_epoch);
                    shortest = next.distance;
                    column = next.column;
                    settled_[column] = settled_epoch;
                    continue;
                }
#endif
                double next_shortest = infinity;
                Index next_column = 0;
                next_index = 0;
                for (std::size_t index = 0; index < pending; ++index) {
                    const Index candidate = remaining_[index];
                    double reduced = row_costs[candidate - 1] -
                        row_potential_[row] -
                        column_potential_[candidate];
                    reduced = std::max(0.0, reduced);
                    const double arrival = shortest + reduced;
                    if (arrival < slack_[candidate]) {
                        slack_[candidate] = arrival;
                        previous_column_[candidate] = column;
                    }
                    const double gap = slack_[candidate];
                    if (gap < next_shortest ||
                        (gap == next_shortest &&
                         (next_column == 0 || candidate < next_column))) {
                        next_shortest = gap;
                        next_column = candidate;
                        next_index = index;
                    }
                }
                shortest = next_shortest;
                column = next_column;
            }
            if (end_column == 0 ||
                !std::isfinite(decrement_distance)) {
                throw std::overflow_error(
                    "alignment cardinality assignment has no decrementing path");
            }

            // Johnson-potential update.  A matched row is reached at the
            // same distance as its matched column because that reverse edge
            // has zero reduced cost.  Capping labels at the terminal distance
            // preserves nonnegative residual reduced costs for unsettled
            // nodes as well.
            Index released_column = end_column;
            while (previous_column_[released_column] != 0) {
                released_column = previous_column_[released_column];
            }
            const Index released_row = column_row_[end_column];
            double next_sink_potential = -infinity;
            double next_source_potential = infinity;
            for (const Index col : matched_columns_) {
                const Index row = column_row_[col];
                const double change = std::min(
                    slack_[col], decrement_distance);
                column_potential_[col] += change;
                row_potential_[row] -= change;
                if (col != released_column) {
                    next_sink_potential = std::max(
                        next_sink_potential, column_potential_[col]);
                }
                if (row != released_row) {
                    next_source_potential = std::min(
                        next_source_potential, -row_potential_[row]);
                }
            }

            // Flip the alternating path backwards.  The first column on the
            // path becomes free, while the row matched to end_column becomes
            // free, reducing the matching cardinality by exactly one.
            Index flip_column = end_column;
            while (previous_column_[flip_column] != 0) {
                const Index predecessor = previous_column_[flip_column];
                const Index moving_row = column_row_[predecessor];
                assignment[moving_row - 1] = flip_column - 1;
                column_row_[flip_column] = moving_row;
                flip_column = predecessor;
            }
            assignment[released_row - 1] = unmatched_index;
            column_row_[flip_column] = 0;
            if (flip_column != released_column) {
                throw std::logic_error(
                    "alignment reverse cardinality path root changed");
            }
            const auto released = std::lower_bound(
                matched_columns_.begin(), matched_columns_.end(),
                released_column);
            if (released == matched_columns_.end() ||
                *released != released_column) {
                throw std::logic_error(
                    "alignment reverse cardinality column is missing");
            }
            matched_columns_.erase(released);
            sink_potential = next_sink_potential;
            source_potential = next_source_potential;
        }
        column_potential_.swap(reverse_full_column_potential_);
        full_column_potentials_valid_ = true;
        return assignment;
    }

    // A cardinality-limited assignment is the same min-cost matching problem
    // with the flow stopped after matched_count augmentations. Unlike the full
    // row assignment below, every augmentation must choose its start row
    // globally. Run the shortest augmenting path directly on the bipartite
    // structure: all free rows are simultaneous roots, column slack stores the
    // current shortest label, and a matched column reaches exactly one row.
    // Each augmentation scans at most every row-column edge once, giving
    // O(row_count * column_count) work per added pair instead of a generic
    // O((row_count + column_count)^2) dense graph search.
    if (matched_count < row_count) {
        const double infinity = std::numeric_limits<double>::infinity();
        std::vector<std::size_t> assignment(row_count, unmatched_index);
        column_row_.assign(column_count + 1, 0);

        if (!reuse_column_potentials ||
            column_potential_.size() != column_count + 1) {
            column_potential_.assign(column_count + 1, 0);
            reuse_column_potentials = false;
        }

        row_potential_.resize(row_count + 1);
        partial_row_distance_.resize(row_count + 1);
        slack_.resize(column_count + 1);
        previous_column_.resize(column_count + 1);
        remaining_.resize(column_count);
        settled_.resize(column_count + 1);
        partial_best_free_row_.resize(column_count + 1);
        partial_best_free_cost_.resize(column_count + 1);
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
        const bool vector_slack = column_count >= 16 &&
            __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512dq") &&
            __builtin_cpu_supports("avx512vl");
#endif

        // Reuse the same column-dual convention as the full Hungarian path.
        // Taking each row minimum after subtracting the column potential gives
        // feasible reduced costs for a fresh cardinality solve, even though
        // the primal matching itself starts empty.
        double source_potential = -infinity;
        double sink_potential = infinity;
        for (std::size_t col = 0; col < column_count; ++col) {
            const double potential = column_potential_[col + 1];
            if (!std::isfinite(potential)) {
                throw std::overflow_error(
                    "alignment assignment potential is out of range");
            }
            sink_potential = std::min(sink_potential, potential);
        }
        for (std::size_t row = 1; row <= row_count; ++row) {
            double minimum = infinity;
            if constexpr (initialized) {
                minimum = row_minima[row - 1].value;
            } else {
                const double* row_costs =
                    costs.data() + (row - 1) * column_count;
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
                if (column_count >= 16 && __builtin_cpu_supports("avx2")) {
                    row_minimum_avx2<true>(
                        row_costs, column_potential_.data() + 1,
                        column_count, minimum);
                } else
#endif
                {
                    for (std::size_t col = 0; col < column_count; ++col) {
                        minimum = std::min(
                            minimum,
                            row_costs[col] - column_potential_[col + 1]);
                    }
                }
            }
            if (!std::isfinite(minimum)) {
                if (reuse_column_potentials) {
                    return solve(
                        costs, row_count, column_count, matched_count, false);
                }
                throw std::overflow_error(
                    "alignment assignment cost is out of range");
            }
            const double potential = -minimum;
            row_potential_[row] = potential;
            source_potential = std::max(source_potential, potential);
        }

        // For a free source row r and a target column j, the initial path
        // label simplifies exactly:
        //
        //   (source_potential - row_potential[r])
        //     + (cost[r,j] + row_potential[r] - column_potential[j])
        //   = source_potential + cost[r,j] - column_potential[j].
        //
        // Therefore each column only needs the minimum raw cost among the
        // currently free rows. The free-row set shrinks monotonically by one
        // row per augmentation, so cache those column minima and rescan a
        // column only when its winning row has just become matched. This
        // removes the previous all-free-rows by all-columns scan from every
        // augmentation while preserving the same shortest-path labels.
        std::fill(partial_best_free_cost_.begin() + 1,
                  partial_best_free_cost_.end(), infinity);
        std::fill(partial_best_free_row_.begin() + 1,
                  partial_best_free_row_.end(), 0);
        for (std::size_t row = 1; row <= row_count; ++row) {
            const double* row_costs =
                costs.data() + (row - 1) * column_count;
            for (std::size_t col = 1; col <= column_count; ++col) {
                const double value = row_costs[col - 1];
                if (value < partial_best_free_cost_[col]) {
                    partial_best_free_cost_[col] = value;
                    partial_best_free_row_[col] = static_cast<Index>(row);
                }
            }
        }

        for (std::size_t flow = 0; flow < matched_count; ++flow) {
            std::fill(slack_.begin() + 1, slack_.end(), infinity);
            std::fill(previous_column_.begin() + 1,
                      previous_column_.end(), 0);
            std::fill(partial_row_distance_.begin() + 1,
                      partial_row_distance_.end(), infinity);
            for (std::size_t col = 1; col <= column_count; ++col) {
                remaining_[col - 1] = static_cast<Index>(col);
            }
            std::size_t pending = column_count;
            bool contiguous_slack = false;
            Index settled_epoch = 0;
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
            if (vector_slack) {
                contiguous_slack = true;
                settled_epoch = next_settled_epoch();
            }
#endif

            const auto select_column = [&]() {
                PartialColumn next{
                    infinity, 0, 0, false};
                for (std::size_t index = 0; index < pending; ++index) {
                    const Index column = remaining_[index];
                    const bool terminal = column_row_[column] == 0;
                    double key = slack_[column];
                    if (terminal) {
                        key += std::max(
                            0.0, column_potential_[column] - sink_potential);
                    }
                    if (key < next.distance || (key == next.distance &&
                        (next.column == 0 ||
                         (terminal != next.terminal
                              ? !terminal
                              : column < next.column)))) {
                        next = {key, column, index, terminal};
                    }
                }
                return next;
            };

            const auto relax_row = [&](Index row, double distance) {
                const double* row_costs =
                    costs.data() + (row - 1) * column_count;
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
                if (contiguous_slack) {
                    return relax_partial_slack_avx512(
                        row_costs, column_potential_.data(), slack_.data(),
                        previous_column_.data(), settled_.data(),
                        column_row_.data(), column_count, distance,
                        -row_potential_[row], sink_potential, row,
                        settled_epoch);
                }
#endif
                for (std::size_t index = 0; index < pending; ++index) {
                    const Index col = remaining_[index];
                    double reduced = row_costs[col - 1] +
                        row_potential_[row] - column_potential_[col];
                    // Feasible potentials make this nonnegative. Clamp the
                    // floating-point residue so Dijkstra keeps its invariant.
                    reduced = std::max(0.0, reduced);
                    const double candidate = distance + reduced;
                    if (candidate < slack_[col]) {
                        slack_[col] = candidate;
                        previous_column_[col] = row;
                    }
                }
                return select_column();
            };

            // Source-to-free-row arcs initialize one multi-source alternating
            // tree. Record every free-row label for the later dual update, but
            // initialize each column directly from its cached best free row.
            for (std::size_t row = 1; row <= row_count; ++row) {
                if (assignment[row - 1] != unmatched_index) {
                    continue;
                }
                const double distance = source_potential - row_potential_[row];
                partial_row_distance_[row] = distance;
            }
            for (std::size_t col = 1; col <= column_count; ++col) {
                Index row = partial_best_free_row_[col];
                if (row == 0 || assignment[row - 1] != unmatched_index) {
                    double minimum = infinity;
                    Index best_row = 0;
                    for (std::size_t candidate = 1;
                         candidate <= row_count; ++candidate) {
                        if (assignment[candidate - 1] != unmatched_index) {
                            continue;
                        }
                        const double value = costs[
                            (candidate - 1) * column_count + col - 1];
                        if (value < minimum) {
                            minimum = value;
                            best_row = static_cast<Index>(candidate);
                        }
                    }
                    if (best_row == 0 || !std::isfinite(minimum)) {
                        throw std::overflow_error(
                            "alignment cardinality assignment has no free row");
                    }
                    partial_best_free_cost_[col] = minimum;
                    partial_best_free_row_[col] = best_row;
                    row = best_row;
                }
                const double row_distance =
                    source_potential - row_potential_[row];
                double reduced = partial_best_free_cost_[col] +
                    row_potential_[row] - column_potential_[col];
                reduced = std::max(0.0, reduced);
                slack_[col] = row_distance + reduced;
                previous_column_[col] = row;
            }

            double augmenting_distance = infinity;
            Index end_column = 0;
            PartialColumn next = select_column();
            while (pending != 0 && next.column != 0 &&
                   std::isfinite(next.distance)) {
                if (next.terminal) {
                    augmenting_distance = next.distance;
                    end_column = next.column;
                    break;
                }
                --pending;
                if (contiguous_slack) {
                    settled_[next.column] = settled_epoch;
                } else {
                    remaining_[next.index] = remaining_[pending];
                }

                const Index row = column_row_[next.column];
                double reduced = -costs[
                    (row - 1) * column_count + next.column - 1] +
                    column_potential_[next.column] - row_potential_[row];
                reduced = std::max(0.0, reduced);
                const double row_distance = next.distance + reduced;
                partial_row_distance_[row] = row_distance;
                next = relax_row(row, row_distance);
            }

            if (!std::isfinite(augmenting_distance) || end_column == 0) {
                throw std::overflow_error(
                    "alignment cardinality assignment has no augmenting path");
            }
            // Updating every node by its shortest label capped at the sink
            // distance preserves feasible reduced costs without continuing
            // Dijkstra after the augmenting endpoint has been settled.
            for (std::size_t row = 1; row <= row_count; ++row) {
                row_potential_[row] += std::min(
                    partial_row_distance_[row], augmenting_distance);
            }
            for (std::size_t col = 1; col <= column_count; ++col) {
                column_potential_[col] += std::min(
                    slack_[col], augmenting_distance);
            }
            sink_potential += augmenting_distance;

            Index column = end_column;
            while (true) {
                const Index row = previous_column_[column];
                if (row == 0 || row > row_count) {
                    throw std::logic_error(
                        "alignment cardinality path has an invalid predecessor");
                }
                const std::size_t old_column = assignment[row - 1];
                assignment[row - 1] = column - 1;
                column_row_[column] = row;
                if (old_column == unmatched_index) {
                    break;
                }
                column = static_cast<Index>(old_column + 1);
            }
        }
        full_column_potentials_valid_ = false;
        return assignment;
    }
    // Row minima give feasible dual values with zero reduced cost on the
    // selected edges. Keep a disjoint subset as the initial matching.
    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<std::size_t> assignment(row_count);
    if (!reuse_column_potentials ||
        column_potential_.size() != column_count + 1) {
        column_potential_.assign(column_count + 1, 0);
        reuse_column_potentials = false;
    }
    row_potential_.resize(row_count + 1);
    column_row_.assign(column_count + 1, 0);
    unmatched_.clear();
    const bool seeded = !preferred.empty();
    if (seeded) {
        row_minimum_column_.resize(row_count + 1);
    }
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
    const bool vector_minimum = column_count >= 16 && __builtin_cpu_supports("avx2");
    const bool vector_slack = column_count >= 16 &&
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512vl");
#endif
    for (std::size_t row = 1; row <= row_count; ++row) {
        const double* row_costs = costs.data() + (row - 1) * column_count;
        std::size_t col = 0;
        double minimum = infinity;
        if constexpr (initialized) {
            minimum = row_minima[row - 1].value;
            col = row_minima[row - 1].column + 1;
        } else
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
        if (vector_minimum) {
            const std::size_t index = reuse_column_potentials
                ? row_minimum_avx2<true>(row_costs, column_potential_.data() + 1, column_count, minimum)
                : row_minimum_avx2<false>(row_costs, nullptr, column_count, minimum);
            col = index + 1;
        } else
#endif
        if (reuse_column_potentials) {
            for (std::size_t candidate = 1; candidate <= column_count; ++candidate) {
                const double reduced = row_costs[candidate - 1] - column_potential_[candidate];
                if (reduced < minimum) {
                    minimum = reduced;
                    col = candidate;
                }
            }
        } else {
            const double* best = std::min_element(row_costs, row_costs + column_count);
            minimum = *best;
            col = static_cast<std::size_t>(best - row_costs) + 1;
        }
        if (!std::isfinite(minimum)) {
            if (reuse_column_potentials) {
                return solve(costs, row_count, column_count);
            }
            throw std::overflow_error("alignment assignment cost is out of range");
        }
        row_potential_[row] = minimum;
        if (seeded) {
            const std::size_t seed_col = preferred[row - 1] + 1;
            if (seed_col > column_count) {
                throw std::invalid_argument(
                    "alignment assignment seed has an out-of-range column");
            }
            row_minimum_column_[row] = static_cast<Index>(col);
            if (row_costs[seed_col - 1] - column_potential_[seed_col] == minimum) {
                column_row_[seed_col] = static_cast<Index>(row);
                assignment[row - 1] = seed_col - 1;
                row_minimum_column_[row] = 0;
            }
        } else if (column_row_[col] == 0) {
            column_row_[col] = static_cast<Index>(row);
            assignment[row - 1] = col - 1;
        } else {
            unmatched_.push_back(static_cast<Index>(row));
        }
    }
    if (seeded) {
        for (std::size_t row = 1; row <= row_count; ++row) {
            const auto column = row_minimum_column_[row];
            if (column != 0) {
                if (column_row_[column] == 0) {
                    column_row_[column] = static_cast<Index>(row);
                    assignment[row - 1] = column - 1;
                } else {
                    unmatched_.push_back(static_cast<Index>(row));
                }
            }
        }
    }
    if (unmatched_.empty()) {
        full_column_potentials_valid_ = true;
        return assignment;
    }

    // Shortest augmenting paths on the reduced-cost bipartite graph.
    // Index zero denotes the temporary unmatched column.
    previous_column_.resize(column_count + 1);
    slack_.resize(column_count + 1);
    remaining_.resize(column_count);
    visited_.reserve(column_count);
    settled_.resize(column_count + 1);

    for (Index row : unmatched_) {
        column_row_[0] = row;
        const double* initial_costs = costs.data() + (row - 1) * column_count;
        const double initial_potential = row_potential_[row];
        double distance = infinity;
        // Every column is reachable from the free row. Initialize its labels
        // in a contiguous pass before the search starts visiting columns.
        Index column = 0;
        for (std::size_t candidate = 1; candidate <= column_count; ++candidate) {
            const double reduced = initial_costs[candidate - 1] - initial_potential
                - column_potential_[candidate];
            slack_[candidate] = reduced;
            previous_column_[candidate] = 0;
            remaining_[candidate - 1] = static_cast<Index>(candidate);
            if (reduced < distance || (reduced == distance &&
                column_row_[candidate] == 0 && column_row_[column] != 0)) {
                distance = reduced;
                column = static_cast<Index>(candidate);
            }
        }
        if (!std::isfinite(distance)) {
            if (reuse_column_potentials) {
                return solve(costs, row_count, column_count);
            }
            throw std::overflow_error("alignment assignment cost is out of range");
        }
        std::size_t pending = column_count - 1;
        remaining_[column - 1] = remaining_[column_count - 1];
        visited_.clear();
        visited_.push_back(0);
        bool contiguous_slack = false;
        Index settled_epoch = 0;
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
        if (vector_slack) {
            contiguous_slack = true;
            settled_epoch = next_settled_epoch();
            settled_[column] = settled_epoch;
        }
#endif
        while (column_row_[column] != 0) {
            visited_.push_back(column);
            const Index active_row = column_row_[column];
            const double* row_costs = costs.data() + (active_row - 1) * column_count;
            const double potential = row_potential_[active_row];
            double shortest = infinity;
            Index next_column = 0;
            std::size_t next_index = 0;
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
            if (contiguous_slack) {
                const ShortestColumn next = update_slack_avx512(
                    row_costs, column_potential_.data(), slack_.data(),
                    previous_column_.data(), settled_.data(),
                    column_row_.data(), column_count,
                    distance, potential, column, settled_epoch);
                shortest = next.distance;
                next_column = next.column;
            } else
#endif
            for (std::size_t index = 0; index < pending; ++index) {
                const Index candidate = remaining_[index];
                const double reduced = row_costs[candidate - 1] - potential - column_potential_[candidate];
                const double arrival = distance + reduced;
                if (arrival < slack_[candidate]) {
                    slack_[candidate] = arrival;
                    previous_column_[candidate] = column;
                }
                const double gap = slack_[candidate];
                if (gap < shortest || (gap == shortest &&
                    (column_row_[candidate] == 0 ? column_row_[next_column] != 0 || candidate < next_column
                                                : column_row_[next_column] != 0 && candidate < next_column))) {
                    shortest = gap;
                    next_column = candidate;
                    next_index = index;
                }
            }
            if (!std::isfinite(shortest)) {
                if (reuse_column_potentials) {
                    return solve(costs, row_count, column_count);
                }
                throw std::overflow_error("alignment assignment cost is out of range");
            }
            distance = shortest;
            --pending;
            if (contiguous_slack) {
                settled_[next_column] = settled_epoch;
            } else {
                remaining_[next_index] = remaining_[pending];
            }
            column = next_column;
        }

        // Store absolute path labels so all dual updates can wait until the
        // augmenting path reaches an unused column.
        row_potential_[row] += distance;
        for (std::size_t index = 1; index < visited_.size(); ++index) {
                const Index reached = visited_[index];
            const double change = distance - slack_[reached];
            row_potential_[column_row_[reached]] += change;
            column_potential_[reached] -= change;
        }
        do {
            const Index previous = previous_column_[column];
            column_row_[column] = column_row_[previous];
            column = previous;
        } while (column != 0);
    }

    for (std::size_t column = 1; column <= column_count; ++column) {
        if (column_row_[column] != 0) {
            assignment[column_row_[column] - 1] = column - 1;
        }
    }
    full_column_potentials_valid_ = true;
    return assignment;
}

}  // namespace pocketregister_native
