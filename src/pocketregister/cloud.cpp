#include "cloud.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
#include <immintrin.h>
#endif

namespace pocketregister_native::detail {

namespace {

enum class AssignmentCostMode { rmsd, half_sum, subnormal };

inline AssignmentCostMode assignment_cost_mode(Loss loss) {
    if (loss.is_rmsd()) return AssignmentCostMode::rmsd;
    return loss.uses_half_sum()
        ? AssignmentCostMode::half_sum
        : AssignmentCostMode::subnormal;
}

template <AssignmentCostMode mode>
inline double assignment_cost(double squared, Loss loss) {
    if constexpr (mode == AssignmentCostMode::rmsd) {
        return squared;
    } else {
        const double lesser = std::min(squared, loss.scale_squared());
        const double greater = std::max(squared, loss.scale_squared());
        if constexpr (mode == AssignmentCostMode::half_sum) {
            const double half_greater = greater * 0.5;
            return lesser * (half_greater / (half_greater + lesser * 0.5));
        } else {
            return lesser / (1 + lesser / greater);
        }
    }
}

inline AssignmentRowMinimum first_minimum(
    AssignmentRowMinimum left, AssignmentRowMinimum right) {
    return right.value < left.value ||
            (right.value == left.value && right.column < left.column)
        ? right
        : left;
}

#pragma omp declare reduction(assignment_minimum : AssignmentRowMinimum : \
    omp_out = first_minimum(omp_out, omp_in)) \
    initializer(omp_priv = AssignmentRowMinimum{ \
        std::numeric_limits<double>::infinity(), \
        std::numeric_limits<std::size_t>::max()})

// Keep coordinate streams contiguous for SIMD across target points.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
__attribute__((target_clones("avx2", "default")))
#endif
bool evaluate_rmsd_cost_row(
    const Vec3& moved, const Axes& target, double* costs) {
    const float* x = target[0].data();
    const float* y = target[1].data();
    const float* z = target[2].data();
    const std::size_t count = target[0].size();
    int invalid = 0;
#pragma omp simd reduction(|:invalid)
    for (std::size_t col = 0; col < count; ++col) {
        const double dx = moved[0] - x[col];
        const double dy = moved[1] - y[col];
        const double dz = moved[2] - z[col];
        const double squared = dx * dx + dy * dy + dz * dz;
        invalid |= !std::isfinite(squared);
        costs[col] = squared;
    }
    return invalid == 0;
}

template <bool reduced, AssignmentCostMode mode>
bool evaluate_assignment_cost_row_scalar(
    const Vec3& moved, const Axes& target, Loss loss, double* costs,
    AssignmentRowMinimum& raw_minimum, const double* column_potentials,
    AssignmentRowMinimum* reduced_minimum) {
    const float* x = target[0].data();
    const float* y = target[1].data();
    const float* z = target[2].data();
    const std::size_t count = target[0].size();
    AssignmentRowMinimum raw{
        std::numeric_limits<double>::infinity(), count};
    AssignmentRowMinimum adjusted{
        std::numeric_limits<double>::infinity(), count};
    int invalid = 0;
#pragma omp simd reduction(assignment_minimum:raw,adjusted) reduction(|:invalid)
    for (std::size_t col = 0; col < count; ++col) {
        const double dx = moved[0] - x[col];
        const double dy = moved[1] - y[col];
        const double dz = moved[2] - z[col];
        const double squared = dx * dx + dy * dy + dz * dz;
        invalid |= !std::isfinite(squared);
        const double cost = assignment_cost<mode>(squared, loss);
        costs[col] = cost;
        raw = first_minimum(raw, {cost, col});
        if constexpr (reduced) {
            const double value = cost - column_potentials[col];
            adjusted = first_minimum(adjusted, {value, col});
        }
    }
    raw_minimum = raw;
    if constexpr (reduced) {
        *reduced_minimum = adjusted;
    }
    return invalid == 0;
}

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
__attribute__((target("avx2")))
AssignmentRowMinimum reduce_minimum4(
    __m256d values, __m256i indices, AssignmentRowMinimum minimum) {
    alignas(32) double lanes[4];
    alignas(32) std::int64_t columns[4];
    _mm256_store_pd(lanes, values);
    _mm256_store_si256(reinterpret_cast<__m256i*>(columns), indices);
    for (std::size_t lane = 0; lane < 4; ++lane) {
        minimum = first_minimum(
            minimum,
            {lanes[lane], static_cast<std::size_t>(columns[lane])});
    }
    return minimum;
}

__attribute__((target("avx512f")))
AssignmentRowMinimum reduce_minimum8(
    __m512d values, __m512i indices, AssignmentRowMinimum minimum) {
    alignas(64) double lanes[8];
    alignas(64) std::int64_t columns[8];
    _mm512_store_pd(lanes, values);
    _mm512_store_si512(columns, indices);
    for (std::size_t lane = 0; lane < 8; ++lane) {
        minimum = first_minimum(
            minimum,
            {lanes[lane], static_cast<std::size_t>(columns[lane])});
    }
    return minimum;
}

template <bool reduced, AssignmentCostMode mode>
__attribute__((target("avx2")))
bool evaluate_assignment_cost_row_avx2(
    const Vec3& moved, const Axes& target, Loss loss, double* costs,
    AssignmentRowMinimum& raw_minimum, const double* column_potentials,
    AssignmentRowMinimum* reduced_minimum) {
    const float* x = target[0].data();
    const float* y = target[1].data();
    const float* z = target[2].data();
    const std::size_t count = target[0].size();
    const __m256d moved_x = _mm256_set1_pd(moved[0]);
    const __m256d moved_y = _mm256_set1_pd(moved[1]);
    const __m256d moved_z = _mm256_set1_pd(moved[2]);
    const __m256d largest =
        _mm256_set1_pd(std::numeric_limits<double>::max());
    const __m256d scale = _mm256_set1_pd(loss.scale_squared());
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d one = _mm256_set1_pd(1.0);
    auto valid = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    auto raw_values =
        _mm256_set1_pd(std::numeric_limits<double>::infinity());
    auto raw_indices = _mm256_set1_epi64x(static_cast<std::int64_t>(count));
    auto reduced_values = raw_values;
    auto reduced_indices = raw_indices;
    auto indices = _mm256_setr_epi64x(0, 1, 2, 3);
    const auto stride = _mm256_set1_epi64x(4);
    std::size_t col = 0;
    for (; col + 4 <= count; col += 4) {
        const __m256d dx =
            _mm256_sub_pd(
                moved_x, _mm256_cvtps_pd(_mm_loadu_ps(x + col)));
        const __m256d dy =
            _mm256_sub_pd(
                moved_y, _mm256_cvtps_pd(_mm_loadu_ps(y + col)));
        const __m256d dz =
            _mm256_sub_pd(
                moved_z, _mm256_cvtps_pd(_mm_loadu_ps(z + col)));
        const __m256d squared = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
            _mm256_mul_pd(dz, dz));
        valid = _mm256_and_pd(
            valid, _mm256_cmp_pd(squared, largest, _CMP_LE_OQ));
        __m256d cost;
        if constexpr (mode == AssignmentCostMode::rmsd) {
            cost = squared;
        } else {
            const __m256d lesser = _mm256_min_pd(squared, scale);
            const __m256d greater = _mm256_max_pd(squared, scale);
            if constexpr (mode == AssignmentCostMode::half_sum) {
                const __m256d half_greater = _mm256_mul_pd(greater, half);
                cost = _mm256_mul_pd(
                    lesser,
                    _mm256_div_pd(
                        half_greater,
                        _mm256_add_pd(
                            half_greater, _mm256_mul_pd(lesser, half))));
            } else {
                cost = _mm256_div_pd(
                    lesser,
                    _mm256_add_pd(
                        one, _mm256_div_pd(lesser, greater)));
            }
        }
        _mm256_storeu_pd(costs + col, cost);
        const __m256d raw_lower =
            _mm256_cmp_pd(cost, raw_values, _CMP_LT_OQ);
        raw_values = _mm256_blendv_pd(raw_values, cost, raw_lower);
        raw_indices = _mm256_castpd_si256(_mm256_blendv_pd(
            _mm256_castsi256_pd(raw_indices),
            _mm256_castsi256_pd(indices), raw_lower));
        if constexpr (reduced) {
            const __m256d adjusted = _mm256_sub_pd(
                cost, _mm256_loadu_pd(column_potentials + col));
            const __m256d adjusted_lower =
                _mm256_cmp_pd(adjusted, reduced_values, _CMP_LT_OQ);
            reduced_values = _mm256_blendv_pd(
                reduced_values, adjusted, adjusted_lower);
            reduced_indices = _mm256_castpd_si256(_mm256_blendv_pd(
                _mm256_castsi256_pd(reduced_indices),
                _mm256_castsi256_pd(indices), adjusted_lower));
        }
        indices = _mm256_add_epi64(indices, stride);
    }
    AssignmentRowMinimum raw{
        std::numeric_limits<double>::infinity(), count};
    AssignmentRowMinimum adjusted{
        std::numeric_limits<double>::infinity(), count};
    raw = reduce_minimum4(raw_values, raw_indices, raw);
    if constexpr (reduced) {
        adjusted = reduce_minimum4(
            reduced_values, reduced_indices, adjusted);
    }
    int invalid = _mm256_movemask_pd(valid) != 15;
    for (; col < count; ++col) {
        const double dx = moved[0] - x[col];
        const double dy = moved[1] - y[col];
        const double dz = moved[2] - z[col];
        const double squared = dx * dx + dy * dy + dz * dz;
        invalid |= !std::isfinite(squared);
        const double cost = assignment_cost<mode>(squared, loss);
        costs[col] = cost;
        raw = first_minimum(raw, {cost, col});
        if constexpr (reduced) {
            adjusted = first_minimum(
                adjusted, {cost - column_potentials[col], col});
        }
    }
    raw_minimum = raw;
    if constexpr (reduced) {
        *reduced_minimum = adjusted;
    }
    return invalid == 0;
}

template <bool reduced, AssignmentCostMode mode>
__attribute__((target("avx512f")))
bool evaluate_assignment_cost_row_avx512(
    const Vec3& moved, const Axes& target, Loss loss, double* costs,
    AssignmentRowMinimum& raw_minimum, const double* column_potentials,
    AssignmentRowMinimum* reduced_minimum) {
    const float* x = target[0].data();
    const float* y = target[1].data();
    const float* z = target[2].data();
    const std::size_t count = target[0].size();
    const __m512d moved_x = _mm512_set1_pd(moved[0]);
    const __m512d moved_y = _mm512_set1_pd(moved[1]);
    const __m512d moved_z = _mm512_set1_pd(moved[2]);
    const __m512d largest =
        _mm512_set1_pd(std::numeric_limits<double>::max());
    const __m512d scale = _mm512_set1_pd(loss.scale_squared());
    const __m512d half = _mm512_set1_pd(0.5);
    const __m512d one = _mm512_set1_pd(1.0);
    __mmask8 valid = 0xff;
    auto raw_values =
        _mm512_set1_pd(std::numeric_limits<double>::infinity());
    auto raw_indices = _mm512_set1_epi64(static_cast<std::int64_t>(count));
    auto reduced_values = raw_values;
    auto reduced_indices = raw_indices;
    auto indices = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    const auto stride = _mm512_set1_epi64(8);
    std::size_t col = 0;
    for (; col + 8 <= count; col += 8) {
        const __m512d dx =
            _mm512_sub_pd(
                moved_x, _mm512_cvtps_pd(_mm256_loadu_ps(x + col)));
        const __m512d dy =
            _mm512_sub_pd(
                moved_y, _mm512_cvtps_pd(_mm256_loadu_ps(y + col)));
        const __m512d dz =
            _mm512_sub_pd(
                moved_z, _mm512_cvtps_pd(_mm256_loadu_ps(z + col)));
        const __m512d squared = _mm512_add_pd(
            _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
            _mm512_mul_pd(dz, dz));
        valid &= _mm512_cmp_pd_mask(squared, largest, _CMP_LE_OQ);
        __m512d cost;
        if constexpr (mode == AssignmentCostMode::rmsd) {
            cost = squared;
        } else {
            const __m512d lesser = _mm512_min_pd(squared, scale);
            const __m512d greater = _mm512_max_pd(squared, scale);
            if constexpr (mode == AssignmentCostMode::half_sum) {
                const __m512d half_greater = _mm512_mul_pd(greater, half);
                cost = _mm512_mul_pd(
                    lesser,
                    _mm512_div_pd(
                        half_greater,
                        _mm512_add_pd(
                            half_greater, _mm512_mul_pd(lesser, half))));
            } else {
                cost = _mm512_div_pd(
                    lesser,
                    _mm512_add_pd(
                        one, _mm512_div_pd(lesser, greater)));
            }
        }
        _mm512_storeu_pd(costs + col, cost);
        const __mmask8 raw_lower =
            _mm512_cmp_pd_mask(cost, raw_values, _CMP_LT_OQ);
        raw_values = _mm512_mask_mov_pd(raw_values, raw_lower, cost);
        raw_indices = _mm512_mask_mov_epi64(
            raw_indices, raw_lower, indices);
        if constexpr (reduced) {
            const __m512d adjusted = _mm512_sub_pd(
                cost, _mm512_loadu_pd(column_potentials + col));
            const __mmask8 adjusted_lower =
                _mm512_cmp_pd_mask(adjusted, reduced_values, _CMP_LT_OQ);
            reduced_values = _mm512_mask_mov_pd(
                reduced_values, adjusted_lower, adjusted);
            reduced_indices = _mm512_mask_mov_epi64(
                reduced_indices, adjusted_lower, indices);
        }
        indices = _mm512_add_epi64(indices, stride);
    }
    AssignmentRowMinimum raw{
        std::numeric_limits<double>::infinity(), count};
    AssignmentRowMinimum adjusted{
        std::numeric_limits<double>::infinity(), count};
    raw = reduce_minimum8(raw_values, raw_indices, raw);
    if constexpr (reduced) {
        adjusted = reduce_minimum8(
            reduced_values, reduced_indices, adjusted);
    }
    int invalid = valid != 0xff;
    for (; col < count; ++col) {
        const double dx = moved[0] - x[col];
        const double dy = moved[1] - y[col];
        const double dz = moved[2] - z[col];
        const double squared = dx * dx + dy * dy + dz * dz;
        invalid |= !std::isfinite(squared);
        const double cost = assignment_cost<mode>(squared, loss);
        costs[col] = cost;
        raw = first_minimum(raw, {cost, col});
        if constexpr (reduced) {
            adjusted = first_minimum(
                adjusted, {cost - column_potentials[col], col});
        }
    }
    raw_minimum = raw;
    if constexpr (reduced) {
        *reduced_minimum = adjusted;
    }
    return invalid == 0;
}
#endif

template <bool reduced, AssignmentCostMode mode>
bool update_assignment_rows_scalar(
    PairGrid& grid, const Cloud& source, const Axes& target,
    const RigidTransform& pose, Loss loss,
    std::span<const double> column_potentials) {
    const std::size_t row_count = source.size();
    const std::size_t column_count = target[0].size();
    for (std::size_t row = 0; row < row_count; ++row) {
        grid.transformed[row] = transform(pose, source[row]);
        if (!evaluate_assignment_cost_row_scalar<reduced, mode>(
                grid.transformed[row], target, loss,
                grid.costs.data() + row * column_count, grid.raw_row_minima[row],
                reduced ? column_potentials.data() : nullptr,
                reduced ? &grid.reduced_row_minima[row] : nullptr)) {
            return false;
        }
    }
    return true;
}

template <bool reduced>
bool update_assignment_rows_scalar(
    PairGrid& grid, const Cloud& source, const Axes& target,
    const RigidTransform& pose, Loss loss,
    std::span<const double> column_potentials,
    AssignmentCostMode mode) {
    switch (mode) {
    case AssignmentCostMode::rmsd:
        return update_assignment_rows_scalar<
            reduced, AssignmentCostMode::rmsd>(
                grid, source, target, pose, loss, column_potentials);
    case AssignmentCostMode::half_sum:
        return update_assignment_rows_scalar<
            reduced, AssignmentCostMode::half_sum>(
                grid, source, target, pose, loss, column_potentials);
    case AssignmentCostMode::subnormal:
        return update_assignment_rows_scalar<
            reduced, AssignmentCostMode::subnormal>(
                grid, source, target, pose, loss, column_potentials);
    }
    return false;
}

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
template <bool reduced, AssignmentCostMode mode>
bool update_assignment_rows_avx2(
    PairGrid& grid, const Cloud& source, const Axes& target,
    const RigidTransform& pose, Loss loss,
    std::span<const double> column_potentials) {
    const std::size_t row_count = source.size();
    const std::size_t column_count = target[0].size();
    for (std::size_t row = 0; row < row_count; ++row) {
        grid.transformed[row] = transform(pose, source[row]);
        if (!evaluate_assignment_cost_row_avx2<reduced, mode>(
                grid.transformed[row], target, loss,
                grid.costs.data() + row * column_count, grid.raw_row_minima[row],
                reduced ? column_potentials.data() : nullptr,
                reduced ? &grid.reduced_row_minima[row] : nullptr)) {
            return false;
        }
    }
    return true;
}

template <bool reduced>
bool update_assignment_rows_avx2(
    PairGrid& grid, const Cloud& source, const Axes& target,
    const RigidTransform& pose, Loss loss,
    std::span<const double> column_potentials,
    AssignmentCostMode mode) {
    switch (mode) {
    case AssignmentCostMode::rmsd:
        return update_assignment_rows_avx2<
            reduced, AssignmentCostMode::rmsd>(
                grid, source, target, pose, loss, column_potentials);
    case AssignmentCostMode::half_sum:
        return update_assignment_rows_avx2<
            reduced, AssignmentCostMode::half_sum>(
                grid, source, target, pose, loss, column_potentials);
    case AssignmentCostMode::subnormal:
        return update_assignment_rows_avx2<
            reduced, AssignmentCostMode::subnormal>(
                grid, source, target, pose, loss, column_potentials);
    }
    return false;
}

template <bool reduced, AssignmentCostMode mode>
__attribute__((target("avx512f")))
bool update_assignment_rows_avx512(
    PairGrid& grid, const Cloud& source, const Axes& target,
    const RigidTransform& pose, Loss loss,
    std::span<const double> column_potentials) {
    const std::size_t row_count = source.size();
    const std::size_t column_count = target[0].size();
    for (std::size_t row = 0; row < row_count; ++row) {
        grid.transformed[row] = transform(pose, source[row]);
        if (!evaluate_assignment_cost_row_avx512<reduced, mode>(
                grid.transformed[row], target, loss,
                grid.costs.data() + row * column_count, grid.raw_row_minima[row],
                reduced ? column_potentials.data() : nullptr,
                reduced ? &grid.reduced_row_minima[row] : nullptr)) {
            return false;
        }
    }
    return true;
}

template <bool reduced>
__attribute__((target("avx512f")))
bool update_assignment_rows_avx512(
    PairGrid& grid, const Cloud& source, const Axes& target,
    const RigidTransform& pose, Loss loss,
    std::span<const double> column_potentials,
    AssignmentCostMode mode) {
    switch (mode) {
    case AssignmentCostMode::rmsd:
        return update_assignment_rows_avx512<
            reduced, AssignmentCostMode::rmsd>(
                grid, source, target, pose, loss, column_potentials);
    case AssignmentCostMode::half_sum:
        return update_assignment_rows_avx512<
            reduced, AssignmentCostMode::half_sum>(
                grid, source, target, pose, loss, column_potentials);
    case AssignmentCostMode::subnormal:
        return update_assignment_rows_avx512<
            reduced, AssignmentCostMode::subnormal>(
                grid, source, target, pose, loss, column_potentials);
    }
    return false;
}
#endif

// Preserve both distance expressions while building the LSAP row and updating
// each target's backward neighbors in ascending source order.
template <bool seeded, bool cached>
bool evaluate_alignment_heap_row(const Point3& source, const Vec3& moved, const Axes& target,
                               const Axes& inverse_target, std::size_t row, double* costs,
                               std::size_t* nearest, double* first, double* second,
                               std::size_t start_col, const double* columns,
                               AssignmentRowMinimum& minimum) {
    const auto count = target[0].size();
    const auto* x = target[0].data();
    const auto* y = target[1].data();
    const auto* z = target[2].data();
    const auto* inverse_x = inverse_target[0].data();
    const auto* inverse_y = inverse_target[1].data();
    const auto* inverse_z = inverse_target[2].data();
    int invalid = 0;
    for (std::size_t col = start_col; col < count; ++col) {
        const double dx = moved[0] - x[col];
        const double dy = moved[1] - y[col];
        const double dz = moved[2] - z[col];
        const double cost = cached ? costs[col] : dx * dx + dy * dy + dz * dz;
        if constexpr (!cached) {
            costs[col] = cost;
        }
        invalid |= !std::isfinite(cost);
        if constexpr (seeded) {
            const double reduced = cost - columns[col];
            if (reduced < minimum.value) {
                minimum = {reduced, col};
            }
        }

        const double bx = inverse_x[col] - source[0];
        const double by = inverse_y[col] - source[1];
        const double bz = inverse_z[col] - source[2];
        const double backward = bx * bx + by * by + bz * bz;
        const double previous = first[col];
        const bool nearer = backward < previous;
        second[col] = nearer ? previous : std::min(second[col], backward);
        first[col] = nearer ? backward : previous;
        nearest[col] = nearer ? row : nearest[col];
    }
    return invalid == 0;
}

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
template <bool reverse>
__attribute__((target("avx2")))
__m256d distance_delta4(double point, const float* sites) {
    const __m256d point_values = _mm256_set1_pd(point);
    const __m256d site_values = _mm256_cvtps_pd(_mm_loadu_ps(sites));
    return reverse ? _mm256_sub_pd(site_values, point_values) : _mm256_sub_pd(point_values, site_values);
}

template <bool reverse, typename Point>
__attribute__((target("avx2")))
__m256d squared_distance4(
    const Point& point, const Axes& sites, std::size_t col) {
    const __m256d dx = distance_delta4<reverse>(point[0], sites[0].data() + col);
    const __m256d dy = distance_delta4<reverse>(point[1], sites[1].data() + col);
    const __m256d dz = distance_delta4<reverse>(point[2], sites[2].data() + col);
    return _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                         _mm256_mul_pd(dz, dz));
}

template <bool seeded, bool cached>
__attribute__((target("avx2")))
bool evaluate_alignment_heap_row_avx2(const Point3& source, const Vec3& moved, const Axes& target,
                                    const Axes& inverse_target, std::size_t row, double* costs,
                                    std::size_t* nearest, double* first, double* second,
                                    std::size_t start_col, const double* columns,
                                    AssignmentRowMinimum& minimum) {
    static_assert(sizeof(std::size_t) == sizeof(double));
    const __m256d row_index = _mm256_castsi256_pd(_mm256_set1_epi64x(row));
    const __m256d largest = _mm256_set1_pd(std::numeric_limits<double>::max());
    __m256d valid = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    auto best_values = _mm256_set1_pd(infinity);
    auto best_indices = _mm256_set1_epi64x(target[0].size());
    auto indices = _mm256_setr_epi64x(0, 1, 2, 3);
    const auto stride = _mm256_set1_epi64x(4);
    std::size_t col = start_col;
    for (; col + 4 <= target[0].size(); col += 4) {
        const __m256d cost = cached ? _mm256_loadu_pd(costs + col)
                                    : squared_distance4<false>(moved, target, col);
        if constexpr (!cached) {
            _mm256_storeu_pd(costs + col, cost);
        }
        valid = _mm256_and_pd(valid, _mm256_cmp_pd(cost, largest, _CMP_LE_OQ));
        if constexpr (seeded) {
            const auto reduced = _mm256_sub_pd(cost, _mm256_loadu_pd(columns + col));
            const auto lower = _mm256_cmp_pd(reduced, best_values, _CMP_LT_OQ);
            best_values = _mm256_blendv_pd(best_values, reduced, lower);
            best_indices = _mm256_castpd_si256(_mm256_blendv_pd(
                _mm256_castsi256_pd(best_indices), _mm256_castsi256_pd(indices), lower));
            indices = _mm256_add_epi64(indices, stride);
        }

        const __m256d backward = squared_distance4<true>(source, inverse_target, col);
        const __m256d prior_first = _mm256_loadu_pd(first + col);
        const __m256d prior_second = _mm256_loadu_pd(second + col);
        const __m256d nearer = _mm256_cmp_pd(backward, prior_first, _CMP_LT_OQ);
        const __m256d backup = _mm256_min_pd(backward, prior_second);
        _mm256_storeu_pd(second + col, _mm256_blendv_pd(backup, prior_first, nearer));
        _mm256_storeu_pd(first + col, _mm256_blendv_pd(prior_first, backward, nearer));
        auto* neighbors = reinterpret_cast<__m256i_u*>(nearest + col);
        const __m256d prior_index = _mm256_castsi256_pd(_mm256_loadu_si256(neighbors));
        _mm256_storeu_si256(neighbors, _mm256_castpd_si256(_mm256_blendv_pd(prior_index, row_index, nearer)));
    }
    if constexpr (seeded) {
        alignas(32) double values[4];
        alignas(32) std::int64_t winners[4];
        _mm256_store_pd(values, best_values);
        _mm256_store_si256(reinterpret_cast<__m256i*>(winners), best_indices);
        for (std::size_t lane = 0; lane < 4; ++lane) {
            const auto index = static_cast<std::size_t>(winners[lane]);
            if (values[lane] < minimum.value || (values[lane] == minimum.value && index < minimum.column)) {
                minimum = {values[lane], index};
            }
        }
    }
    const bool valid_tail = evaluate_alignment_heap_row<seeded, cached>(
        source, moved, target, inverse_target, row, costs, nearest, first, second, col, columns, minimum);
    return valid_tail && _mm256_movemask_pd(valid) == 15;
}
#endif

}  // namespace

PairGrid::PairGrid(
    MatchWorkspace& workspace, std::size_t rows, std::size_t columns)
    : transformed(workspace.transformed), costs(workspace.costs),
      raw_row_minima(workspace.raw_row_minima),
      reduced_row_minima(workspace.reduced_row_minima),
      row_count(rows), column_count(columns) {
    if (rows > columns) {
        throw std::invalid_argument(
            "alignment assignment requires rows not to exceed columns");
    }
    transformed.resize(rows);
    raw_row_minima.resize(rows);
    reduced_row_minima.resize(rows);
    // Every active row is overwritten before use. Retain the initialized
    // high-water size across mixed-size pairs to avoid zero-filling tails.
    if (rows != 0 && columns > costs.max_size() / rows) {
        throw std::length_error(
            "alignment point count is too large for dense matching");
    }
    if (costs.size() < rows * columns) {
        costs.resize(rows * columns);
    }
}

void PairGrid::remember(const RigidTransform& pose, Loss loss) {
    cached_transform = pose;
    cached_loss = loss;
    raw_row_minima_valid = false;
}

AssignmentGridUpdate PairGrid::update_assignment(
    const Cloud& source, const Axes& target,
    const RigidTransform& pose, Loss loss,
    std::span<const double> column_potentials,
    bool reduced_minima) {
    if (cached_loss == loss && cached_transform &&
        cached_transform->rotation == pose.rotation &&
        cached_transform->translation == pose.translation) {
        return {true, false};
    }
    cached_transform.reset();
    raw_row_minima_valid = false;
    if (source.size() != row_count || target[0].size() != column_count) {
        return {false, false};
    }
    if (reduced_minima && column_potentials.size() != column_count) {
        return {false, false};
    }
    const AssignmentCostMode mode = assignment_cost_mode(loss);
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
    if (column_count >= 4 && __builtin_cpu_supports("avx2")) {
        const bool valid = reduced_minima
            ? update_assignment_rows_avx2<true>(
                *this, source, target, pose, loss, column_potentials, mode)
            : update_assignment_rows_avx2<false>(
                *this, source, target, pose, loss, column_potentials, mode);
        if (!valid) return {false, false};
    } else
#endif
    {
        const bool valid = reduced_minima
            ? update_assignment_rows_scalar<true>(
                *this, source, target, pose, loss, column_potentials, mode)
            : update_assignment_rows_scalar<false>(
                *this, source, target, pose, loss, column_potentials, mode);
        if (!valid) return {false, false};
    }
    remember(pose, loss);
    raw_row_minima_valid = true;
    return {true, true};
}

bool evaluate_rmsd_costs(
    const Vec3& moved, const Axes& target, double* costs) {
    return evaluate_rmsd_cost_row(moved, target, costs);
}

bool evaluate_assignment_costs(
    const Vec3& moved, const Axes& target, Loss loss, double* costs,
    AssignmentRowMinimum& raw_minimum,
    const double* column_potentials,
    AssignmentRowMinimum* reduced_minimum) {
    const AssignmentCostMode mode = assignment_cost_mode(loss);
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
    if (target[0].size() >= 4 && __builtin_cpu_supports("avx2")) {
        if (reduced_minimum) {
            switch (mode) {
            case AssignmentCostMode::rmsd:
                return evaluate_assignment_cost_row_avx2<
                    true, AssignmentCostMode::rmsd>(
                        moved, target, loss, costs, raw_minimum,
                        column_potentials, reduced_minimum);
            case AssignmentCostMode::half_sum:
                return evaluate_assignment_cost_row_avx2<
                    true, AssignmentCostMode::half_sum>(
                        moved, target, loss, costs, raw_minimum,
                        column_potentials, reduced_minimum);
            case AssignmentCostMode::subnormal:
                return evaluate_assignment_cost_row_avx2<
                    true, AssignmentCostMode::subnormal>(
                        moved, target, loss, costs, raw_minimum,
                        column_potentials, reduced_minimum);
            }
        }
        switch (mode) {
        case AssignmentCostMode::rmsd:
            return evaluate_assignment_cost_row_avx2<
                false, AssignmentCostMode::rmsd>(
                    moved, target, loss, costs, raw_minimum, nullptr, nullptr);
        case AssignmentCostMode::half_sum:
            return evaluate_assignment_cost_row_avx2<
                false, AssignmentCostMode::half_sum>(
                    moved, target, loss, costs, raw_minimum, nullptr, nullptr);
        case AssignmentCostMode::subnormal:
            return evaluate_assignment_cost_row_avx2<
                false, AssignmentCostMode::subnormal>(
                    moved, target, loss, costs, raw_minimum, nullptr, nullptr);
        }
    }
#endif
    if (reduced_minimum) {
        switch (mode) {
        case AssignmentCostMode::rmsd:
            return evaluate_assignment_cost_row_scalar<
                true, AssignmentCostMode::rmsd>(
                    moved, target, loss, costs, raw_minimum,
                    column_potentials, reduced_minimum);
        case AssignmentCostMode::half_sum:
            return evaluate_assignment_cost_row_scalar<
                true, AssignmentCostMode::half_sum>(
                    moved, target, loss, costs, raw_minimum,
                    column_potentials, reduced_minimum);
        case AssignmentCostMode::subnormal:
            return evaluate_assignment_cost_row_scalar<
                true, AssignmentCostMode::subnormal>(
                    moved, target, loss, costs, raw_minimum,
                    column_potentials, reduced_minimum);
        }
    }
    switch (mode) {
    case AssignmentCostMode::rmsd:
        return evaluate_assignment_cost_row_scalar<
            false, AssignmentCostMode::rmsd>(
                moved, target, loss, costs, raw_minimum, nullptr, nullptr);
    case AssignmentCostMode::half_sum:
        return evaluate_assignment_cost_row_scalar<
            false, AssignmentCostMode::half_sum>(
                moved, target, loss, costs, raw_minimum, nullptr, nullptr);
    case AssignmentCostMode::subnormal:
        return evaluate_assignment_cost_row_scalar<
            false, AssignmentCostMode::subnormal>(
                moved, target, loss, costs, raw_minimum, nullptr, nullptr);
    }
    return false;
}

bool evaluate_alignment_assignment_row(
    const Point3& source, const Vec3& moved, const Axes& target,
    const Axes& inverse_target, std::size_t row, double* costs,
    std::size_t* nearest, double* first, double* second,
    const double* columns, AssignmentRowMinimum& minimum,
    bool seeded, bool cached) {
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
    if (target[0].size() >= 4 && __builtin_cpu_supports("avx2")) {
        if (seeded) {
            return cached
                ? evaluate_alignment_heap_row_avx2<true, true>(
                    source, moved, target, inverse_target, row, costs, nearest,
                    first, second, 0, columns, minimum)
                : evaluate_alignment_heap_row_avx2<true, false>(
                    source, moved, target, inverse_target, row, costs, nearest,
                    first, second, 0, columns, minimum);
        }
        return cached
            ? evaluate_alignment_heap_row_avx2<false, true>(
                source, moved, target, inverse_target, row, costs, nearest,
                first, second, 0, columns, minimum)
            : evaluate_alignment_heap_row_avx2<false, false>(
                source, moved, target, inverse_target, row, costs, nearest,
                first, second, 0, columns, minimum);
    }
#endif
    if (seeded) {
        return cached
            ? evaluate_alignment_heap_row<true, true>(
                source, moved, target, inverse_target, row, costs, nearest,
                first, second, 0, columns, minimum)
            : evaluate_alignment_heap_row<true, false>(
                source, moved, target, inverse_target, row, costs, nearest,
                first, second, 0, columns, minimum);
    }
    return cached
        ? evaluate_alignment_heap_row<false, true>(
            source, moved, target, inverse_target, row, costs, nearest,
            first, second, 0, columns, minimum)
        : evaluate_alignment_heap_row<false, false>(
            source, moved, target, inverse_target, row, costs, nearest,
            first, second, 0, columns, minimum);
}

PreparedCloud center(
    const float* data, std::size_t count,
    bool build_axes) {
    PreparedCloud cloud;
    cloud.points.resize(count);
    std::array<long double, 3> sums{};
    for (std::size_t index = 0; index < count; ++index) {
        Point3 point{
            data[index * 3], data[index * 3 + 1], data[index * 3 + 2]};
        if (!is_finite(point)) {
            throw std::invalid_argument("alignment coordinates must be finite");
        }
        cloud.points[index] = point;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            sums[axis] += point[axis];
        }
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
        cloud.mean[axis] = static_cast<double>(sums[axis] / count);
    }
    if (build_axes) {
        for (auto& axis : cloud.axes) {
            axis.resize(count);
        }
    }
    for (std::size_t index = 0; index < count; ++index) {
        Point3& point = cloud.points[index];
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const double centered =
                static_cast<double>(point[axis]) - cloud.mean[axis];
            if (!std::isfinite(centered) ||
                std::abs(centered) > std::numeric_limits<float>::max()) {
                throw std::overflow_error(
                    "alignment centered coordinates are out of float32 range");
            }
            point[axis] = static_cast<float>(centered);
            if (build_axes) {
                cloud.axes[axis][index] = point[axis];
            }
        }
        if (!is_finite(point)) {
            throw std::overflow_error("alignment centered coordinates are out of range");
        }
    }
    return cloud;
}

void prepare_axes(PreparedCloud& cloud) {
    for (std::size_t axis = 0; axis < cloud.axes.size(); ++axis) {
        cloud.axes[axis].reserve(cloud.points.size());
        for (const Point3& point : cloud.points) {
            cloud.axes[axis].push_back(point[axis]);
        }
    }
}

void prepare_pca_axes(PreparedCloud& cloud) {
    if (cloud.points.size() <= 1) {
        cloud.pca_axes.reset();
        return;
    }
    Mat3 covariance{};
    const double mass = 1.0 / static_cast<double>(cloud.points.size());
    for (const Point3& point : cloud.points) {
        for (std::size_t row = 0; row < 3; ++row) {
            const double weighted = mass * point[row];
            for (std::size_t col = 0; col < 3; ++col) {
                covariance[row][col] += weighted * point[col];
            }
        }
    }
    for (int row = 0; row < 3; ++row) {
        for (int col = row + 1; col < 3; ++col) {
            covariance[col][row] = covariance[row][col];
        }
    }
    cloud.pca_axes = principal_axes(covariance);
}

void restore_translation(RigidTransform& pose, const Vec3& source_mean, const Vec3& target_mean) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
        long double translation = static_cast<long double>(pose.translation[axis]) + target_mean[axis];
        for (std::size_t col = 0; col < 3; ++col) {
            translation -= static_cast<long double>(pose.rotation[axis][col]) * source_mean[col];
        }
        pose.translation[axis] = static_cast<double>(translation);
    }
    if (!is_finite(pose.translation)) {
        throw std::overflow_error("alignment translation is out of range");
    }
}

template <typename LeftPoint, typename RightPoint>
double checked_squared_distance(
    const LeftPoint& left, const RightPoint& right) {
    const double squared = squared_distance(left, right);
    if (!std::isfinite(squared)) {
        throw std::overflow_error("alignment squared distance is out of range");
    }
    return squared;
}

struct ProfileQuantile {
    std::size_t left;
    std::size_t right;
    double alpha;
};

ProfileQuantile profile_quantile_index(std::size_t q, std::size_t quantiles, std::size_t last) {
    const double index = (static_cast<double>(q) + 0.5) / static_cast<double>(quantiles)
        * static_cast<double>(last);
    const auto left = static_cast<std::size_t>(index);
    return {left, std::min(left + 1, last), index - left};
}

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
__attribute__((target_clones("avx2", "default")))
#endif
bool profile_distances(
    const Point3& point, const Axes& axes,
    std::span<double> distances) {
    const auto* x = axes[0].data();
    const auto* y = axes[1].data();
    const auto* z = axes[2].data();
    int invalid = 0;
#pragma omp simd reduction(|:invalid)
    for (std::size_t col = 0; col < distances.size(); ++col) {
        const double dx = point[0] - x[col];
        const double dy = point[1] - y[col];
        const double dz = point[2] - z[col];
        const double squared = dx * dx + dy * dy + dz * dz;
        distances[col] = squared;
        invalid |= !std::isfinite(squared);
    }
    return invalid == 0;
}

std::vector<float> distance_profiles(
    const PreparedCloud& cloud, std::size_t quantiles) {
    const auto count = cloud.points.size();
    if (count < 2 || quantiles == 0) {
        throw std::invalid_argument(
            "distance profiles require at least two points and one quantile");
    }
    if (quantiles > std::vector<float>().max_size() / count) {
        throw std::length_error("alignment distance profiles are too large");
    }
    std::vector<float> result(count * quantiles);
    std::array<ProfileQuantile, 8> default_indices;
    const bool default_quantiles = quantiles == default_indices.size();
    if (default_quantiles) {
        for (std::size_t q = 0; q < quantiles; ++q) {
            default_indices[q] = profile_quantile_index(q, quantiles, count - 2);
        }
    }
    std::vector<double> distances(count - 1);
    for (std::size_t row = 0; row < count; ++row) {
        if (!profile_distances(cloud.points[row], cloud.axes, distances)) {
            throw std::overflow_error("alignment squared distance is out of range");
        }
        // Replace the diagonal entry with the last column, which is omitted by the scan.
        if (row < distances.size()) {
            distances[row] = checked_squared_distance(cloud.points[row], cloud.points.back());
        }
        std::sort(distances.begin(), distances.end());
        if (default_quantiles) {
            // Squared distances have the same ranks. Interpolate only after taking roots.
            for (std::size_t q = 0; q < default_indices.size(); ++q) {
                const auto [left, right, alpha] = default_indices[q];
                const double value = std::lerp(
                    std::sqrt(distances[left]),
                    std::sqrt(distances[right]), alpha);
                if (value > std::numeric_limits<float>::max()) {
                    throw std::overflow_error(
                        "alignment distance profile is out of float32 range");
                }
                result[q * count + row] = static_cast<float>(value);
            }
        } else {
            // Reuse roots when a custom schedule references many of the same ranks.
            for (double& squared : distances) {
                squared = std::sqrt(squared);
            }
            for (std::size_t q = 0; q < quantiles; ++q) {
                const auto [left, right, alpha] = profile_quantile_index(q, quantiles, count - 2);
                const double value =
                    std::lerp(distances[left], distances[right], alpha);
                if (value > std::numeric_limits<float>::max()) {
                    throw std::overflow_error(
                        "alignment distance profile is out of float32 range");
                }
                result[q * count + row] = static_cast<float>(value);
            }
        }
    }
    return result;
}

template <std::size_t fixed_quantiles = 0>
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
__attribute__((target_clones("avx2", "default")))
#endif
bool profile_cost_row(
    const float* source, const float* target, std::size_t row,
    std::size_t source_count, std::size_t target_count,
    std::size_t quantiles, double* costs) {
    const std::size_t features = fixed_quantiles == 0 ? quantiles : fixed_quantiles;
    const double divisor = static_cast<double>(features);
    int invalid = 0;
#pragma omp simd reduction(|:invalid)
    for (std::size_t col = 0; col < target_count; ++col) {
        double cost = 0;
        for (std::size_t q = 0; q < features; ++q) {
            const double delta = source[q * source_count + row] -
                target[q * target_count + col];
            cost += (delta * delta) / divisor;
        }
        invalid |= !std::isfinite(cost);
        costs[col] = cost;
    }
    return invalid == 0;
}

std::vector<std::size_t> profile_assignment(
    const PreparedCloud& source, const PreparedCloud& target, std::size_t quantiles,
    CostBuffer& costs, LinearAssignment& assignment,
    std::size_t matched_count = 0) {
    const std::size_t source_count = source.points.size();
    const std::size_t target_count = target.points.size();
    const auto evaluate_row = quantiles == 8 ? profile_cost_row<8> : profile_cost_row<>;
    for (std::size_t row = 0; row < source_count; ++row) {
        if (!evaluate_row(
                source.distance_profiles.data(),
                target.distance_profiles.data(), row,
                source_count, target_count, quantiles,
                costs.data() + row * target_count)) {
            throw std::overflow_error("alignment distance profile cost is out of range");
        }
    }
    const std::size_t cardinality = matched_count == 0
        ? source_count : matched_count;
    return assignment.solve(
        costs, source_count, target_count, cardinality);
}

RigidTransform distance_profile_seed(
    const PreparedCloud& source, const PreparedCloud& target,
    MatchWorkspace& workspace, std::size_t matched_count) {
    const RigidTransform identity;
    const auto seed = profile_assignment(
        source, target, distance_profile_quantile_count,
        workspace.costs, workspace.assignment, matched_count);
    const double mass = 1.0 / static_cast<double>(
        assignment_cardinality(seed));
    FitMoments moments;
    for (std::size_t row = 0; row < source.points.size(); ++row) {
        if (seed[row] != unmatched_index) {
            moments.add(
                source.points[row], target.points[seed[row]], mass);
        }
    }
    const auto profile_fit = moments.fit(identity.rotation);
    if (!profile_fit) {
        throw std::overflow_error(
            "alignment distance-profile seed pose is out of range");
    }
    return *profile_fit;
}

}  // namespace pocketregister_native::detail

