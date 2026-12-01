#include "alignment_search_common.hpp"
#include "rmsd_search.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
#include <immintrin.h>
#endif

namespace pocketregister_native::detail {
namespace {

struct FittedAssignment {
    RigidTransform pose{};
    double loss = infinity;
    std::size_t id = 0;
};

struct RotationQuery {
    const std::vector<std::size_t>* assignment = nullptr;
    const FittedAssignment* fitted = nullptr;
    std::size_t columns_offset = 0;
    bool has_columns = false;
    double loss = infinity;
    bool assignment_cache_hit = false;
};

struct HardState {
    const std::vector<std::size_t>* assignment = nullptr;
    std::size_t columns_offset = 0;
    bool has_columns = false;
    const FittedAssignment* fitted = nullptr;
};

struct DualPool {
    std::size_t append(std::span<const double> columns) {
        const std::size_t offset = values.size();
        values.insert(values.end(), columns.begin(), columns.end());
        return offset;
    }

    std::size_t append_zero(std::size_t count) {
        const std::size_t offset = values.size();
        values.resize(offset + count, 0);
        return offset;
    }

    std::span<const double> view(
        std::size_t offset, std::size_t count) const {
        return std::span<const double>(values).subspan(offset, count);
    }

    std::vector<double> values;
};

template <std::size_t inline_capacity>
struct SmallIdSet {
    bool contains(std::size_t value) const {
        return std::find(begin(), end(), value) != end();
    }

    void push_back(std::size_t value) {
        if (overflow.empty() && inline_size < inline_capacity) {
            inline_values[inline_size++] = value;
            return;
        }
        if (overflow.empty()) {
            overflow.assign(
                inline_values.begin(), inline_values.begin() + inline_size);
        }
        overflow.push_back(value);
    }

    std::size_t size() const {
        return overflow.empty() ? inline_size : overflow.size();
    }

    const std::size_t* begin() const {
        return overflow.empty() ? inline_values.data() : overflow.data();
    }

    const std::size_t* end() const {
        return begin() + size();
    }

    std::array<std::size_t, inline_capacity> inline_values{};
    std::size_t inline_size = 0;
    std::vector<std::size_t> overflow;
};

struct RelaxedPose {
    std::string_view source;
    Mat3 rotation;
};

struct RelaxedPoses {
    std::array<RelaxedPose, 4> values{};
    std::size_t count = 0;

    const RelaxedPose* begin() const { return values.data(); }
    const RelaxedPose* end() const { return values.data() + count; }
};

struct QueryAnalysis {
    bool dual_certificate = false;
    bool row_bijection = false;
    bool column_bijection = false;
};

struct RelaxationWorkspace {
    explicit RelaxationWorkspace(std::size_t count)
        : row_assignment(count),
          column_assignment(count),
          inverted_assignment(count),
          column_value(count),
          row_degree(count),
          column_degree(count),
          marks(count * 2) {}

    std::uint32_t next_epoch() {
        ++epoch;
        if (epoch == 0) {
            std::fill(marks.begin(), marks.end(), 0);
            epoch = 1;
        }
        return epoch;
    }

    std::vector<std::size_t> row_assignment;
    std::vector<std::size_t> column_assignment;
    std::vector<std::size_t> inverted_assignment;
    std::vector<double> column_value;
    std::vector<std::size_t> row_degree;
    std::vector<std::size_t> column_degree;
    std::vector<std::uint32_t> marks;
    std::uint32_t epoch = 0;
};

constexpr std::uint32_t relax_row = 1U << 0;
constexpr std::uint32_t relax_column = 1U << 1;
constexpr std::uint32_t relax_mutual = 1U << 2;
constexpr std::uint32_t relax_collision_balanced = 1U << 3;
constexpr std::uint32_t all_relaxations = (1U << 4) - 1;

std::optional<RigidTransform> fit_rmsd_pose(
    const Cloud& source, const Cloud& target,
    const std::vector<std::size_t>& assignment,
    std::size_t matched_count) {
    const double mass = 1.0 / static_cast<double>(matched_count);
    if (matched_count == source.size() && source.size() == target.size()) {
        Mat3 moment{};
        for (std::size_t row = 0; row < source.size(); ++row) {
            accumulate_cross(
                moment, source[row], target[assignment[row]], mass);
        }
        const auto rotation = fit_rotation(moment);
        return rotation
            ? std::optional<RigidTransform>(RigidTransform{*rotation, {}})
            : std::nullopt;
    }
    FitMoments moments;
    for (std::size_t row = 0; row < source.size(); ++row) {
        if (assignment[row] == unmatched_index) {
            continue;
        }
        moments.add(source[row], target[assignment[row]], mass);
    }
    // The assignment cache assumes that one assignment has one deterministic
    // fitted successor. In rank-deficient cases (notably K == 1), use the
    // identity as the canonical rotation among equally optimal solutions
    // instead of inheriting the query pose.
    return moments.fit(RigidTransform{}.rotation);
}

std::vector<Mat3> strict_pca_rotations(
    const PreparedCloud& source, const PreparedCloud& target) {
    const auto rotations = proper_sign_pca_rotations(source, target);
    if (!rotations) {
        return {};
    }

    std::vector<Mat3> unique;
    unique.reserve(4);
    for (const Mat3& rotation : *rotations) {
        if (std::find(unique.begin(), unique.end(), rotation) == unique.end()) {
            unique.push_back(rotation);
        }
    }
    return unique;
}

enum class RelaxationKernel { scalar, avx2, avx512 };

RelaxationKernel relaxation_kernel(std::size_t count) {
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
    if (count >= 4 && __builtin_cpu_supports("avx2")) {
        return RelaxationKernel::avx2;
    }
#else
    static_cast<void>(count);
#endif
    return RelaxationKernel::scalar;
}

QueryAnalysis finish_query_analysis(
    std::size_t count, QueryAnalysis analysis,
    RelaxationWorkspace& workspace, std::uint32_t epoch) {
    const std::uint32_t* row_columns = workspace.marks.data();
    std::uint32_t* column_rows = workspace.marks.data() + count;
    analysis.row_bijection = std::all_of(
        row_columns, row_columns + count,
        [epoch](std::uint32_t used) { return used == epoch; });

    bool column_bijection = true;
    for (std::size_t col = 0; col < count; ++col) {
        const std::size_t row = workspace.column_assignment[col];
        if (row == count || column_rows[row] == epoch) {
            column_bijection = false;
            break;
        }
        column_rows[row] = epoch;
        workspace.inverted_assignment[row] = col;
    }
    analysis.column_bijection = column_bijection;
    return analysis;
}

QueryAnalysis analyze_query_scalar(
    const CostBuffer& costs, std::size_t count,
    std::span<const std::size_t> parent_assignment,
    std::span<const double> parent_columns,
    RelaxationWorkspace& workspace) {
    QueryAnalysis analysis;
    std::fill(
        workspace.column_assignment.begin(),
        workspace.column_assignment.end(), count);
    std::fill(
        workspace.column_value.begin(),
        workspace.column_value.end(), infinity);
    const std::uint32_t epoch = workspace.next_epoch();
    std::uint32_t* row_columns = workspace.marks.data();
    analysis.dual_certificate =
        parent_assignment.size() == count && parent_columns.size() == count;

    for (std::size_t row = 0; row < count; ++row) {
        const double* row_costs = costs.data() + row * count;
        std::size_t row_best = 0;
        double row_minimum = row_costs[0];
        const double row_dual = analysis.dual_certificate
            ? row_costs[parent_assignment[row]] -
                parent_columns[parent_assignment[row]]
            : 0;
        for (std::size_t col = 0; col < count; ++col) {
            const double cost = row_costs[col];
            if (cost < row_minimum) {
                row_minimum = cost;
                row_best = col;
            }
            if (cost < workspace.column_value[col]) {
                workspace.column_value[col] = cost;
                workspace.column_assignment[col] = row;
            }
            if (analysis.dual_certificate &&
                row_dual + parent_columns[col] > cost) {
                analysis.dual_certificate = false;
            }
        }
        workspace.row_assignment[row] = row_best;
        row_columns[row_best] = epoch;
    }
    return finish_query_analysis(count, analysis, workspace, epoch);
}

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
__attribute__((target("avx2")))
QueryAnalysis analyze_query_avx2(
    const CostBuffer& costs, std::size_t count,
    std::span<const std::size_t> parent_assignment,
    std::span<const double> parent_columns,
    RelaxationWorkspace& workspace) {
    QueryAnalysis analysis;
    std::fill(
        workspace.column_assignment.begin(),
        workspace.column_assignment.end(), count);
    std::fill(
        workspace.column_value.begin(),
        workspace.column_value.end(), infinity);
    const std::uint32_t epoch = workspace.next_epoch();
    std::uint32_t* row_columns = workspace.marks.data();
    analysis.dual_certificate =
        parent_assignment.size() == count && parent_columns.size() == count;

    for (std::size_t row = 0; row < count; ++row) {
        const double* row_costs = costs.data() + row * count;
        __m256d row_values = _mm256_set1_pd(infinity);
        __m256i row_indices = _mm256_set1_epi64x(count);
        __m256i indices = _mm256_setr_epi64x(0, 1, 2, 3);
        const __m256i stride = _mm256_set1_epi64x(4);
        const double row_dual = analysis.dual_certificate
            ? row_costs[parent_assignment[row]] -
                parent_columns[parent_assignment[row]]
            : 0;
        const __m256d row_duals = _mm256_set1_pd(row_dual);
        std::size_t col = 0;
        for (; col + 4 <= count; col += 4) {
            const __m256d cost = _mm256_loadu_pd(row_costs + col);
            const __m256d lower =
                _mm256_cmp_pd(cost, row_values, _CMP_LT_OQ);
            row_values = _mm256_blendv_pd(row_values, cost, lower);
            row_indices = _mm256_castpd_si256(_mm256_blendv_pd(
                _mm256_castsi256_pd(row_indices),
                _mm256_castsi256_pd(indices), lower));

            const __m256d old_columns =
                _mm256_loadu_pd(workspace.column_value.data() + col);
            const __m256d column_lower =
                _mm256_cmp_pd(cost, old_columns, _CMP_LT_OQ);
            _mm256_storeu_pd(
                workspace.column_value.data() + col,
                _mm256_blendv_pd(old_columns, cost, column_lower));
            const __m256i old_rows = _mm256_loadu_si256(
                reinterpret_cast<const __m256i_u*>(
                    workspace.column_assignment.data() + col));
            const __m256i row_values_i = _mm256_set1_epi64x(row);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i_u*>(
                    workspace.column_assignment.data() + col),
                _mm256_castpd_si256(_mm256_blendv_pd(
                    _mm256_castsi256_pd(old_rows),
                    _mm256_castsi256_pd(row_values_i), column_lower)));
            if (analysis.dual_certificate) {
                const __m256d dual = _mm256_add_pd(
                    row_duals, _mm256_loadu_pd(parent_columns.data() + col));
                if (_mm256_movemask_pd(
                        _mm256_cmp_pd(dual, cost, _CMP_GT_OQ)) != 0) {
                    analysis.dual_certificate = false;
                }
            }
            indices = _mm256_add_epi64(indices, stride);
        }
        alignas(32) double lane_values[4];
        alignas(32) std::int64_t lane_indices[4];
        _mm256_store_pd(lane_values, row_values);
        _mm256_store_si256(
            reinterpret_cast<__m256i*>(lane_indices), row_indices);
        double row_minimum = infinity;
        std::size_t row_best = count;
        for (std::size_t lane = 0; lane < 4; ++lane) {
            const std::size_t candidate =
                static_cast<std::size_t>(lane_indices[lane]);
            if (lane_values[lane] < row_minimum ||
                (lane_values[lane] == row_minimum && candidate < row_best)) {
                row_minimum = lane_values[lane];
                row_best = candidate;
            }
        }
        for (; col < count; ++col) {
            const double cost = row_costs[col];
            if (cost < row_minimum ||
                (cost == row_minimum && col < row_best)) {
                row_minimum = cost;
                row_best = col;
            }
            if (cost < workspace.column_value[col]) {
                workspace.column_value[col] = cost;
                workspace.column_assignment[col] = row;
            }
            if (analysis.dual_certificate &&
                row_dual + parent_columns[col] > cost) {
                analysis.dual_certificate = false;
            }
        }
        workspace.row_assignment[row] = row_best;
        row_columns[row_best] = epoch;
    }
    return finish_query_analysis(count, analysis, workspace, epoch);
}

__attribute__((target("avx512f")))
QueryAnalysis analyze_query_avx512(
    const CostBuffer& costs, std::size_t count,
    std::span<const std::size_t> parent_assignment,
    std::span<const double> parent_columns,
    RelaxationWorkspace& workspace) {
    QueryAnalysis analysis;
    std::fill(
        workspace.column_assignment.begin(),
        workspace.column_assignment.end(), count);
    std::fill(
        workspace.column_value.begin(),
        workspace.column_value.end(), infinity);
    const std::uint32_t epoch = workspace.next_epoch();
    std::uint32_t* row_columns = workspace.marks.data();
    analysis.dual_certificate =
        parent_assignment.size() == count && parent_columns.size() == count;

    for (std::size_t row = 0; row < count; ++row) {
        const double* row_costs = costs.data() + row * count;
        __m512d row_values = _mm512_set1_pd(infinity);
        __m512i row_indices = _mm512_set1_epi64(count);
        __m512i indices = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
        const __m512i stride = _mm512_set1_epi64(8);
        const double row_dual = analysis.dual_certificate
            ? row_costs[parent_assignment[row]] -
                parent_columns[parent_assignment[row]]
            : 0;
        const __m512d row_duals = _mm512_set1_pd(row_dual);
        std::size_t col = 0;
        for (; col + 8 <= count; col += 8) {
            const __m512d cost = _mm512_loadu_pd(row_costs + col);
            const __mmask8 lower =
                _mm512_cmp_pd_mask(cost, row_values, _CMP_LT_OQ);
            row_values = _mm512_mask_mov_pd(row_values, lower, cost);
            row_indices = _mm512_mask_mov_epi64(
                row_indices, lower, indices);

            const __m512d old_columns =
                _mm512_loadu_pd(workspace.column_value.data() + col);
            const __mmask8 column_lower =
                _mm512_cmp_pd_mask(cost, old_columns, _CMP_LT_OQ);
            _mm512_storeu_pd(
                workspace.column_value.data() + col,
                _mm512_mask_mov_pd(old_columns, column_lower, cost));
            const __m512i old_rows = _mm512_loadu_si512(
                workspace.column_assignment.data() + col);
            _mm512_storeu_si512(
                workspace.column_assignment.data() + col,
                _mm512_mask_mov_epi64(
                    old_rows, column_lower, _mm512_set1_epi64(row)));
            if (analysis.dual_certificate) {
                const __m512d dual = _mm512_add_pd(
                    row_duals, _mm512_loadu_pd(parent_columns.data() + col));
                if (_mm512_cmp_pd_mask(dual, cost, _CMP_GT_OQ) != 0) {
                    analysis.dual_certificate = false;
                }
            }
            indices = _mm512_add_epi64(indices, stride);
        }
        alignas(64) double lane_values[8];
        alignas(64) std::int64_t lane_indices[8];
        _mm512_store_pd(lane_values, row_values);
        _mm512_store_si512(lane_indices, row_indices);
        double row_minimum = infinity;
        std::size_t row_best = count;
        for (std::size_t lane = 0; lane < 8; ++lane) {
            const std::size_t candidate =
                static_cast<std::size_t>(lane_indices[lane]);
            if (lane_values[lane] < row_minimum ||
                (lane_values[lane] == row_minimum && candidate < row_best)) {
                row_minimum = lane_values[lane];
                row_best = candidate;
            }
        }
        for (; col < count; ++col) {
            const double cost = row_costs[col];
            if (cost < row_minimum ||
                (cost == row_minimum && col < row_best)) {
                row_minimum = cost;
                row_best = col;
            }
            if (cost < workspace.column_value[col]) {
                workspace.column_value[col] = cost;
                workspace.column_assignment[col] = row;
            }
            if (analysis.dual_certificate &&
                row_dual + parent_columns[col] > cost) {
                analysis.dual_certificate = false;
            }
        }
        workspace.row_assignment[row] = row_best;
        row_columns[row_best] = epoch;
    }
    return finish_query_analysis(count, analysis, workspace, epoch);
}

__attribute__((target("avx2")))
bool evaluate_rmsd_row_avx2(
    const Vec3& moved, const Axes& target, double* costs) {
    const std::size_t count = target[0].size();
    const __m256d moved_x = _mm256_set1_pd(moved[0]);
    const __m256d moved_y = _mm256_set1_pd(moved[1]);
    const __m256d moved_z = _mm256_set1_pd(moved[2]);
    const __m256d largest =
        _mm256_set1_pd(std::numeric_limits<double>::max());
    __m256d valid = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    std::size_t col = 0;
    for (; col + 4 <= count; col += 4) {
        const __m256d dx = _mm256_sub_pd(
            moved_x, _mm256_loadu_pd(target[0].data() + col));
        const __m256d dy = _mm256_sub_pd(
            moved_y, _mm256_loadu_pd(target[1].data() + col));
        const __m256d dz = _mm256_sub_pd(
            moved_z, _mm256_loadu_pd(target[2].data() + col));
        const __m256d squared = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
            _mm256_mul_pd(dz, dz));
        _mm256_storeu_pd(costs + col, squared);
        valid = _mm256_and_pd(
            valid, _mm256_cmp_pd(squared, largest, _CMP_LE_OQ));
    }
    int invalid = _mm256_movemask_pd(valid) != 15;
    for (; col < count; ++col) {
        const double dx = moved[0] - target[0][col];
        const double dy = moved[1] - target[1][col];
        const double dz = moved[2] - target[2][col];
        const double squared = dx * dx + dy * dy + dz * dz;
        costs[col] = squared;
        invalid |= !std::isfinite(squared);
    }
    return invalid == 0;
}

__attribute__((target("avx512f")))
bool evaluate_rmsd_row_avx512(
    const Vec3& moved, const Axes& target, double* costs) {
    const std::size_t count = target[0].size();
    const __m512d moved_x = _mm512_set1_pd(moved[0]);
    const __m512d moved_y = _mm512_set1_pd(moved[1]);
    const __m512d moved_z = _mm512_set1_pd(moved[2]);
    const __m512d largest =
        _mm512_set1_pd(std::numeric_limits<double>::max());
    __mmask8 valid = 0xff;
    std::size_t col = 0;
    for (; col + 8 <= count; col += 8) {
        const __m512d dx = _mm512_sub_pd(
            moved_x, _mm512_loadu_pd(target[0].data() + col));
        const __m512d dy = _mm512_sub_pd(
            moved_y, _mm512_loadu_pd(target[1].data() + col));
        const __m512d dz = _mm512_sub_pd(
            moved_z, _mm512_loadu_pd(target[2].data() + col));
        const __m512d squared = _mm512_add_pd(
            _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
            _mm512_mul_pd(dz, dz));
        _mm512_storeu_pd(costs + col, squared);
        valid &= _mm512_cmp_pd_mask(squared, largest, _CMP_LE_OQ);
    }
    int invalid = valid != 0xff;
    for (; col < count; ++col) {
        const double dx = moved[0] - target[0][col];
        const double dy = moved[1] - target[1][col];
        const double dz = moved[2] - target[2][col];
        const double squared = dx * dx + dy * dy + dz * dz;
        costs[col] = squared;
        invalid |= !std::isfinite(squared);
    }
    return invalid == 0;
}
#endif

QueryAnalysis analyze_query(
    const CostBuffer& costs, std::size_t count,
    std::span<const std::size_t> parent_assignment,
    std::span<const double> parent_columns,
    RelaxationWorkspace& workspace, RelaxationKernel kernel) {
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
    if (kernel == RelaxationKernel::avx512) {
        return analyze_query_avx512(
            costs, count, parent_assignment, parent_columns, workspace);
    }
    if (kernel == RelaxationKernel::avx2) {
        return analyze_query_avx2(
            costs, count, parent_assignment, parent_columns, workspace);
    }
#endif
    return analyze_query_scalar(
        costs, count, parent_assignment, parent_columns, workspace);
}

std::optional<QueryAnalysis> update_and_analyze_query(
    PairGrid& grid, const Cloud& source, const Axes& target,
    const RigidTransform& pose,
    std::span<const std::size_t> parent_assignment,
    std::span<const double> parent_columns,
    RelaxationWorkspace& workspace, RelaxationKernel kernel) {
    const std::size_t count = source.size();
    if (grid.cached_loss == Loss::rmsd() && grid.cached_transform &&
        grid.cached_transform->rotation == pose.rotation &&
        grid.cached_transform->translation == pose.translation) {
        return analyze_query(
            grid.costs, count, parent_assignment, parent_columns,
            workspace, kernel);
    }
    grid.cached_transform.reset();
    grid.raw_row_minima_valid = false;
    if (count != grid.row_count || target[0].size() != grid.column_count) {
        return std::nullopt;
    }
    for (std::size_t row = 0; row < count; ++row) {
        grid.transformed[row] = transform(pose, source[row]);
        double* row_costs = grid.costs.data() + row * count;
        bool valid;
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
        if (kernel == RelaxationKernel::avx512) {
            valid = evaluate_rmsd_row_avx512(
                grid.transformed[row], target, row_costs);
        } else if (kernel == RelaxationKernel::avx2) {
            valid = evaluate_rmsd_row_avx2(
                grid.transformed[row], target, row_costs);
        } else
#endif
        {
            valid = evaluate_costs(
                grid.transformed[row], target, Loss::rmsd(), row_costs);
        }
        if (!valid) {
            return std::nullopt;
        }
    }
    grid.remember(pose, Loss::rmsd());
    return analyze_query(
        grid.costs, count, parent_assignment, parent_columns,
        workspace, kernel);
}

void relaxed_neighbors_scalar(
    const Cloud& source, const Axes& target_axes, const Mat3& rotation,
    RelaxationWorkspace& workspace) {
    const std::size_t count = source.size();
    for (std::size_t row = 0; row < count; ++row) {
        const Vec3 moved = rotate(rotation, source[row]);
        double best = -infinity;
        std::size_t best_col = 0;
        for (std::size_t col = 0; col < count; ++col) {
            const double score = moved[0] * target_axes[0][col] +
                moved[1] * target_axes[1][col] +
                moved[2] * target_axes[2][col];
            if (score > best) {
                best = score;
                best_col = col;
            }
            if (score > workspace.column_value[col]) {
                workspace.column_value[col] = score;
                workspace.column_assignment[col] = row;
            }
        }
        workspace.row_assignment[row] = best_col;
    }
}

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
__attribute__((target("avx2")))
void relaxed_neighbors_avx2(
    const Cloud& source, const Axes& target_axes, const Mat3& rotation,
    RelaxationWorkspace& workspace) {
    const std::size_t count = source.size();
    for (std::size_t row = 0; row < count; ++row) {
        const Vec3 moved = rotate(rotation, source[row]);
        const __m256d moved_x = _mm256_set1_pd(moved[0]);
        const __m256d moved_y = _mm256_set1_pd(moved[1]);
        const __m256d moved_z = _mm256_set1_pd(moved[2]);
        __m256d best_values = _mm256_set1_pd(-infinity);
        __m256i best_indices = _mm256_set1_epi64x(count);
        __m256i indices = _mm256_setr_epi64x(0, 1, 2, 3);
        const __m256i stride = _mm256_set1_epi64x(4);
        std::size_t col = 0;
        for (; col + 4 <= count; col += 4) {
            const __m256d score = _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_mul_pd(
                        moved_x, _mm256_loadu_pd(target_axes[0].data() + col)),
                    _mm256_mul_pd(
                        moved_y, _mm256_loadu_pd(target_axes[1].data() + col))),
                _mm256_mul_pd(
                    moved_z, _mm256_loadu_pd(target_axes[2].data() + col)));
            const __m256d row_higher =
                _mm256_cmp_pd(score, best_values, _CMP_GT_OQ);
            best_values = _mm256_blendv_pd(best_values, score, row_higher);
            best_indices = _mm256_castpd_si256(_mm256_blendv_pd(
                _mm256_castsi256_pd(best_indices),
                _mm256_castsi256_pd(indices), row_higher));

            const __m256d old_values =
                _mm256_loadu_pd(workspace.column_value.data() + col);
            const __m256d column_higher =
                _mm256_cmp_pd(score, old_values, _CMP_GT_OQ);
            _mm256_storeu_pd(
                workspace.column_value.data() + col,
                _mm256_blendv_pd(old_values, score, column_higher));
            const __m256i old_rows = _mm256_loadu_si256(
                reinterpret_cast<const __m256i_u*>(
                    workspace.column_assignment.data() + col));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i_u*>(
                    workspace.column_assignment.data() + col),
                _mm256_castpd_si256(_mm256_blendv_pd(
                    _mm256_castsi256_pd(old_rows),
                    _mm256_castsi256_pd(_mm256_set1_epi64x(row)),
                    column_higher)));
            indices = _mm256_add_epi64(indices, stride);
        }
        alignas(32) double lane_values[4];
        alignas(32) std::int64_t lane_indices[4];
        _mm256_store_pd(lane_values, best_values);
        _mm256_store_si256(
            reinterpret_cast<__m256i*>(lane_indices), best_indices);
        double best = -infinity;
        std::size_t best_col = count;
        for (std::size_t lane = 0; lane < 4; ++lane) {
            const std::size_t candidate =
                static_cast<std::size_t>(lane_indices[lane]);
            if (lane_values[lane] > best ||
                (lane_values[lane] == best && candidate < best_col)) {
                best = lane_values[lane];
                best_col = candidate;
            }
        }
        for (; col < count; ++col) {
            const double score = moved[0] * target_axes[0][col] +
                moved[1] * target_axes[1][col] +
                moved[2] * target_axes[2][col];
            if (score > best || (score == best && col < best_col)) {
                best = score;
                best_col = col;
            }
            if (score > workspace.column_value[col]) {
                workspace.column_value[col] = score;
                workspace.column_assignment[col] = row;
            }
        }
        workspace.row_assignment[row] = best_col;
    }
}

__attribute__((target("avx512f")))
void relaxed_neighbors_avx512(
    const Cloud& source, const Axes& target_axes, const Mat3& rotation,
    RelaxationWorkspace& workspace) {
    const std::size_t count = source.size();
    for (std::size_t row = 0; row < count; ++row) {
        const Vec3 moved = rotate(rotation, source[row]);
        const __m512d moved_x = _mm512_set1_pd(moved[0]);
        const __m512d moved_y = _mm512_set1_pd(moved[1]);
        const __m512d moved_z = _mm512_set1_pd(moved[2]);
        __m512d best_values = _mm512_set1_pd(-infinity);
        __m512i best_indices = _mm512_set1_epi64(count);
        __m512i indices = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
        const __m512i stride = _mm512_set1_epi64(8);
        std::size_t col = 0;
        for (; col + 8 <= count; col += 8) {
            const __m512d score = _mm512_add_pd(
                _mm512_add_pd(
                    _mm512_mul_pd(
                        moved_x, _mm512_loadu_pd(target_axes[0].data() + col)),
                    _mm512_mul_pd(
                        moved_y, _mm512_loadu_pd(target_axes[1].data() + col))),
                _mm512_mul_pd(
                    moved_z, _mm512_loadu_pd(target_axes[2].data() + col)));
            const __mmask8 row_higher =
                _mm512_cmp_pd_mask(score, best_values, _CMP_GT_OQ);
            best_values = _mm512_mask_mov_pd(
                best_values, row_higher, score);
            best_indices = _mm512_mask_mov_epi64(
                best_indices, row_higher, indices);

            const __m512d old_values =
                _mm512_loadu_pd(workspace.column_value.data() + col);
            const __mmask8 column_higher =
                _mm512_cmp_pd_mask(score, old_values, _CMP_GT_OQ);
            _mm512_storeu_pd(
                workspace.column_value.data() + col,
                _mm512_mask_mov_pd(old_values, column_higher, score));
            const __m512i old_rows = _mm512_loadu_si512(
                workspace.column_assignment.data() + col);
            _mm512_storeu_si512(
                workspace.column_assignment.data() + col,
                _mm512_mask_mov_epi64(
                    old_rows, column_higher, _mm512_set1_epi64(row)));
            indices = _mm512_add_epi64(indices, stride);
        }
        alignas(64) double lane_values[8];
        alignas(64) std::int64_t lane_indices[8];
        _mm512_store_pd(lane_values, best_values);
        _mm512_store_si512(lane_indices, best_indices);
        double best = -infinity;
        std::size_t best_col = count;
        for (std::size_t lane = 0; lane < 8; ++lane) {
            const std::size_t candidate =
                static_cast<std::size_t>(lane_indices[lane]);
            if (lane_values[lane] > best ||
                (lane_values[lane] == best && candidate < best_col)) {
                best = lane_values[lane];
                best_col = candidate;
            }
        }
        for (; col < count; ++col) {
            const double score = moved[0] * target_axes[0][col] +
                moved[1] * target_axes[1][col] +
                moved[2] * target_axes[2][col];
            if (score > best || (score == best && col < best_col)) {
                best = score;
                best_col = col;
            }
            if (score > workspace.column_value[col]) {
                workspace.column_value[col] = score;
                workspace.column_assignment[col] = row;
            }
        }
        workspace.row_assignment[row] = best_col;
    }
}
#endif

RelaxedPoses relaxed_poses(
    const Cloud& source, const Cloud& target, const Axes& target_axes,
    const Mat3& rotation, std::uint32_t relaxation_mask,
    RelaxationWorkspace& workspace, RelaxationKernel kernel) {
    const std::size_t count = source.size();
    std::fill(
        workspace.column_assignment.begin(),
        workspace.column_assignment.end(), 0);
    std::fill(
        workspace.column_value.begin(),
        workspace.column_value.end(), -infinity);
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__)
    if (kernel == RelaxationKernel::avx512) {
        relaxed_neighbors_avx512(
            source, target_axes, rotation, workspace);
    } else if (kernel == RelaxationKernel::avx2) {
        relaxed_neighbors_avx2(
            source, target_axes, rotation, workspace);
    } else
#endif
    {
        relaxed_neighbors_scalar(
            source, target_axes, rotation, workspace);
    }

    Mat3 row_moment{}, column_moment{}, mutual_moment{};
    Mat3 balanced_row_moment{}, balanced_column_moment{};
    Mat3 collision_balanced_moment{};
    const double mass = 1.0 / static_cast<double>(count);
    for (std::size_t index = 0; index < count; ++index) {
        accumulate_cross(
            row_moment, source[index],
            target[workspace.row_assignment[index]], mass);
        accumulate_cross(
            column_moment, source[workspace.column_assignment[index]],
            target[index], mass);
    }
    std::fill(
        workspace.row_degree.begin(), workspace.row_degree.end(), 0);
    std::fill(
        workspace.column_degree.begin(), workspace.column_degree.end(), 0);
    std::size_t mutual_count = 0;
    for (std::size_t row = 0; row < count; ++row) {
        const std::size_t col = workspace.row_assignment[row];
        ++workspace.row_degree[col];
        if (workspace.column_assignment[col] == row) {
            ++mutual_count;
        }
    }
    for (std::size_t col = 0; col < count; ++col) {
        ++workspace.column_degree[workspace.column_assignment[col]];
    }

    if (mutual_count != 0) {
        const double mutual_mass =
            1.0 / static_cast<double>(mutual_count);
        for (std::size_t row = 0; row < count; ++row) {
            const std::size_t col = workspace.row_assignment[row];
            if (workspace.column_assignment[col] == row) {
                accumulate_cross(
                    mutual_moment, source[row], target[col], mutual_mass);
            }
        }
    }

    const std::size_t occupied_targets = std::count_if(
        workspace.row_degree.begin(), workspace.row_degree.end(),
        [](std::size_t degree) { return degree != 0; });
    const std::size_t occupied_sources = std::count_if(
        workspace.column_degree.begin(), workspace.column_degree.end(),
        [](std::size_t degree) { return degree != 0; });
    for (std::size_t row = 0; row < count; ++row) {
        const std::size_t col = workspace.row_assignment[row];
        const double weight = 1.0 /
            static_cast<double>(occupied_targets * workspace.row_degree[col]);
        accumulate_cross(
            balanced_row_moment, source[row], target[col], weight);
    }
    for (std::size_t col = 0; col < count; ++col) {
        const std::size_t row = workspace.column_assignment[col];
        const double weight = 1.0 /
            static_cast<double>(occupied_sources * workspace.column_degree[row]);
        accumulate_cross(
            balanced_column_moment, source[row], target[col], weight);
    }
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            collision_balanced_moment[row][col] = std::midpoint(
                balanced_row_moment[row][col],
                balanced_column_moment[row][col]);
        }
    }

    RelaxedPoses result;
    const auto add = [&](std::uint32_t flag, std::string_view source_name,
                         const Mat3& moment) {
        if (!(relaxation_mask & flag)) {
            return;
        }
        const auto candidate = fit_rotation(moment);
        if (!candidate) {
            throw std::overflow_error(
                "RMSD relaxation Horn fit is out of range");
        }
        const bool duplicate = std::any_of(
            result.begin(), result.end(),
            [&](const RelaxedPose& pose) {
                return pose.rotation == *candidate;
            });
        if (!duplicate) {
            result.values[result.count++] = RelaxedPose{source_name, *candidate};
        }
    };
    add(relax_row, "row", row_moment);
    add(relax_column, "column", column_moment);
    if (mutual_count != 0) {
        add(relax_mutual, "mutual", mutual_moment);
    }
    add(relax_collision_balanced, "collision_balanced",
        collision_balanced_moment);
    return result;
}

}  // namespace

RMSDSearchResult search_rmsd_prepared(
    PreparedCloud& source, PreparedCloud& target,
    std::size_t matched_count,
    std::uint32_t relaxation_mask, std::size_t beam_size,
    bool profile_seed, std::size_t pca_seed_count,
    std::size_t cross_seed_beam_size) {
    const std::size_t source_count = source.points.size();
    const std::size_t target_count = target.points.size();
    if (relaxation_mask & ~all_relaxations) {
        throw std::invalid_argument(
            "RMSD search: unknown relaxation mask");
    }
    if (beam_size == 0) {
        throw std::invalid_argument(
            "RMSD search: beam size must be positive");
    }
    if (pca_seed_count == 0 || pca_seed_count > 4) {
        throw std::invalid_argument(
            "RMSD search: PCA seed count must be in [1, 4]");
    }
    if (cross_seed_beam_size == 0 ||
        cross_seed_beam_size > pca_seed_count) {
        throw std::invalid_argument(
            "RMSD search: cross-seed beam must be in [1, PCA seed count]");
    }
    if (profile_seed && relaxation_mask != 0) {
        throw std::invalid_argument(
            "RMSD search: profile seed cannot be combined with relaxation");
    }
    if (profile_seed &&
        (pca_seed_count != 4 || cross_seed_beam_size != 4)) {
        throw std::invalid_argument(
            "RMSD search: profile seed requires the full four-PCA width");
    }
    if (source_count != target_count && relaxation_mask != 0) {
        throw std::invalid_argument(
            "RMSD relaxation requires equal point counts");
    }
    if (matched_count == 0 || matched_count > source_count) {
        throw std::invalid_argument(
            "RMSD search matched count must be in [1, source count]");
    }
    if (matched_count != source_count && relaxation_mask != 0) {
        throw std::invalid_argument(
            "RMSD relaxation requires all source points to be matched");
    }
    const auto start = SearchClock::now();
    const std::size_t count = source_count;
    auto& x = source;
    auto& y = target;

    RMSDSearchResult result;
    result.profile_seed = profile_seed;
    result.relaxation_beam_size = beam_size;
    if (source_count == 1) {
        result.best.assignment = {0};
        result.best.transform.translation = y.points[0];
        restore_translation(result.best.transform, x.mean, y.mean);
        result.total_ns = search_ns(start);
        return result;
    }

    std::vector<Mat3> pca = strict_pca_rotations(x, y);
    if (pca.empty()) {
        throw std::runtime_error("RMSD search: pca_degenerate");
    }
    if (pca.size() > pca_seed_count) {
        pca.resize(pca_seed_count);
    }
    result.pca_candidates = pca.size();
    result.cross_seed_beam_size = std::min(
        cross_seed_beam_size, pca.size());

    MatchWorkspace workspace;
    PairGrid costs(workspace, source_count, target_count);
    auto& assignment_solver = workspace.assignment;
    std::optional<RelaxationWorkspace> relaxation_workspace;
    if (relaxation_mask != 0) {
        relaxation_workspace.emplace(count);
    }
    const RelaxationKernel selected_relaxation_kernel =
        relaxation_kernel(count);
    DualPool dual_pool;
    std::unordered_map<
        RigidTransform, RotationQuery, TransformHash<RigidTransform>>
        rotation_queries;
    std::unordered_map<std::vector<std::size_t>, FittedAssignment, AssignmentHash> fits;
    if (relaxation_mask == 0) {
        rotation_queries.reserve(24);
        fits.reserve(16);
        result.basins.reserve(
            pca.size() + static_cast<std::size_t>(profile_seed));
        result.steps.reserve(profile_seed ? 25 : 24);
    } else if (beam_size == 1 && result.cross_seed_beam_size == 1) {
        rotation_queries.reserve(32);
        fits.reserve(24);
        result.basins.reserve(8);
        result.steps.reserve(32);
        result.relaxation_trace.reserve(16);
        dual_pool.values.reserve(count * 32);
    } else {
        rotation_queries.reserve(64);
        fits.reserve(48);
        result.basins.reserve(24);
        result.steps.reserve(40);
        result.relaxation_trace.reserve(40);
        dual_pool.values.reserve(count * 64);
    }
    std::optional<HardState> best;

    struct InternedAssignment {
        const std::vector<std::size_t>* assignment;
        const FittedAssignment* fitted;
        bool cache_hit;
    };

    const auto intern_assignment = [&](std::vector<std::size_t> assignment)
            -> InternedAssignment {
        auto [fit, inserted] = fits.try_emplace(std::move(assignment));
        if (!inserted) {
            return {&fit->first, &fit->second, true};
        }
        try {
            const auto fitted_pose = fit_rmsd_pose(
                x.points, y.points, fit->first, matched_count);
            if (!fitted_pose) {
                throw std::overflow_error(
                    "RMSD search: rigid fit is out of range");
            }
            const double fitted_loss = rmsd_loss_at_transform(
                x.points, y.points, *fitted_pose, fit->first, matched_count);
            fit->second = FittedAssignment{
                *fitted_pose, fitted_loss, fits.size() - 1};
        } catch (...) {
            fits.erase(fit);
            throw;
        }
        return {&fit->first, &fit->second, false};
    };

    const auto update_best = [&](const HardState& state, std::size_t pca_index,
                                 std::size_t stage, std::string_view source_name) {
        if (!best || state.fitted->loss < best->fitted->loss) {
            best = state;
            result.best_pca = pca_index;
            result.best_stage = stage;
            result.best_source = source_name;
        }
    };

    const auto exact_query = [&](const RigidTransform& pose)
            -> std::pair<const RotationQuery*, bool> {
        auto [query, inserted] = rotation_queries.try_emplace(pose);
        if (!inserted) {
            return {&query->second, true};
        }
        try {
            auto solved = solve_assignment_at_transform(
                x.points, y.axes, pose, Loss::rmsd(),
                costs, assignment_solver, false,
                nullptr, nullptr, nullptr, true, matched_count);
            if (!solved) {
                throw std::overflow_error(
                    "RMSD search: RMSD costs are out of range");
            }
            std::size_t columns_offset = 0;
            bool has_columns = false;
            if (relaxation_mask != 0) {
                const auto solved_columns =
                    assignment_solver.column_potentials();
                columns_offset = dual_pool.append(solved_columns);
                has_columns = true;
            }
            const InternedAssignment interned =
                intern_assignment(std::move(solved->assignment));
            query->second = RotationQuery{
                interned.assignment,
                interned.fitted,
                columns_offset,
                has_columns,
                solved->loss,
                interned.cache_hit};
        } catch (...) {
            rotation_queries.erase(query);
            throw;
        }
        return {&query->second, false};
    };

    const auto close_from_pose = [&](const RigidTransform& initial_pose,
                                         std::size_t pca_index,
                                         std::size_t stage,
                                         std::string_view source_name) {
        const std::size_t basin_index = result.basins.size();
        RMSDBasin basin;
        basin.index = basin_index;
        RigidTransform pose = initial_pose;
        SmallIdSet<8> seen_assignments;
        std::optional<HardState> state;

        for (std::size_t iteration = 0;; ++iteration) {
            const auto [query_ptr, rotation_cache_hit] = exact_query(pose);
            const RotationQuery& query = *query_ptr;

            const FittedAssignment& fitted = *query.fitted;
            const bool repeated = seen_assignments.contains(fitted.id);
            if (!repeated) {
                seen_assignments.push_back(fitted.id);
            }
            if (!state || fitted.loss < state->fitted->loss) {
                state = HardState{
                    query.assignment,
                    query.columns_offset,
                    query.has_columns,
                    query.fitted};
                update_best(*state, pca_index, stage, source_name);
            }

            result.steps.push_back(RMSDClosureStep{
                basin_index,
                iteration,
                transform_key(pose),
                fitted.id,
                rotation_cache_hit,
                rotation_cache_hit || query.assignment_cache_hit,
                repeated,
                query.loss,
                fitted.loss,
                std::sqrt(query.loss),
                std::sqrt(fitted.loss),
            });
            ++basin.queries;

            if (repeated) {
                basin.unique_assignments = seen_assignments.size();
                basin.repeated_assignment_id = fitted.id;
                basin.best_loss = state->fitted->loss;
                basin.best_rmsd = std::sqrt(state->fitted->loss);
                break;
            }
            pose = fitted.pose;
        }
        result.basins.push_back(basin);
        return *state;
    };

    const auto evaluate_relaxation = [&](const RelaxedPose& proposal,
                                         const HardState& parent,
                                         std::size_t pca_index,
                                         std::size_t round) {
        std::string_view resolution = "cache";
        const RigidTransform proposal_pose{proposal.rotation, {}};
        auto [query, inserted] = rotation_queries.try_emplace(proposal_pose);
        if (inserted) {
            try {
                const std::span<const double> parent_columns =
                    parent.has_columns
                    ? dual_pool.view(parent.columns_offset, count)
                    : std::span<const double>{};
                const auto analysis = update_and_analyze_query(
                    costs, x.points, y.axes, proposal_pose,
                    *parent.assignment, parent_columns,
                    *relaxation_workspace, selected_relaxation_kernel);
                if (!analysis) {
                    throw std::overflow_error(
                        "RMSD relaxation costs are out of range");
                }
                std::vector<std::size_t> assignment;
                std::size_t columns_offset = 0;
                bool has_columns = true;
                const std::vector<std::size_t>* assignment_ptr = nullptr;
                const FittedAssignment* fitted_ptr = nullptr;
                bool assignment_cache_hit = false;
                if (analysis->dual_certificate) {
                    assignment_ptr = parent.assignment;
                    fitted_ptr = parent.fitted;
                    columns_offset = parent.columns_offset;
                    assignment_cache_hit = true;
                    resolution = "dual";
                    ++result.relaxation_dual_certificates;
                } else if (analysis->row_bijection) {
                    assignment = relaxation_workspace->row_assignment;
                    columns_offset = dual_pool.append_zero(count);
                    resolution = "row_bijection";
                    ++result.relaxation_row_bijections;
                } else if (analysis->column_bijection) {
                    assignment = relaxation_workspace->inverted_assignment;
                    columns_offset = dual_pool.append(
                        relaxation_workspace->column_value);
                    resolution = "column_bijection";
                    ++result.relaxation_column_bijections;
                } else {
                    assignment = assignment_solver.solve_seeded(
                        costs.costs, *parent.assignment, parent_columns);
                    const auto solved_columns =
                        assignment_solver.column_potentials();
                    columns_offset = dual_pool.append(solved_columns);
                    resolution = "lsap";
                    ++result.relaxation_lsap_solves;
                }
                if (!assignment_ptr) {
                    const InternedAssignment interned =
                        intern_assignment(std::move(assignment));
                    assignment_ptr = interned.assignment;
                    fitted_ptr = interned.fitted;
                    assignment_cache_hit = interned.cache_hit;
                }
                const double loss = mean_assignment_cost(
                    costs.costs, count, *assignment_ptr, matched_count);
                query->second = RotationQuery{
                    assignment_ptr,
                    fitted_ptr,
                    columns_offset,
                    has_columns,
                    loss,
                    assignment_cache_hit};
            } catch (...) {
                rotation_queries.erase(query);
                throw;
            }
        }

        const FittedAssignment& fitted = *query->second.fitted;
        HardState child{
            query->second.assignment,
            query->second.columns_offset,
            query->second.has_columns,
            query->second.fitted,
        };
        update_best(child, pca_index, round + 1, proposal.source);
        result.relaxation_trace.push_back(RMSDRelaxationCandidate{
            pca_index,
            round,
            parent.fitted->id,
            proposal.source,
            resolution,
            transform_key(proposal.rotation),
            fitted.id,
            query->second.loss,
            fitted.loss,
            false,
        });
        ++result.relaxation_candidates;
        return child;
    };

    struct BeamCandidate {
        HardState state;
        std::size_t trace_index;
        std::string_view source;
        double parent_loss;
    };

    std::vector<std::size_t> active_pca(pca.size());
    std::iota(active_pca.begin(), active_pca.end(), 0);
    if (result.cross_seed_beam_size < pca.size()) {
        if (result.cross_seed_beam_size == 1) {
            std::size_t best_pca = 0;
            double best_loss = infinity;
            for (std::size_t pca_index = 0;
                 pca_index < pca.size(); ++pca_index) {
                const auto [query, cache_hit] = exact_query(
                    RigidTransform{pca[pca_index], {}});
                static_cast<void>(cache_hit);
                result.pca_screening_fitted_rmsd[pca_index] =
                    std::sqrt(query->fitted->loss);
                if (query->fitted->loss < best_loss) {
                    best_loss = query->fitted->loss;
                    best_pca = pca_index;
                }
            }
            active_pca.assign(1, best_pca);
        } else {
            std::vector<std::pair<double, std::size_t>> ranked;
            ranked.reserve(pca.size());
            for (std::size_t pca_index = 0;
                 pca_index < pca.size(); ++pca_index) {
                const auto [query, cache_hit] = exact_query(
                    RigidTransform{pca[pca_index], {}});
                static_cast<void>(cache_hit);
                result.pca_screening_fitted_rmsd[pca_index] =
                    std::sqrt(query->fitted->loss);
                ranked.emplace_back(query->fitted->loss, pca_index);
            }
            std::stable_sort(
                ranked.begin(), ranked.end(),
                [](const auto& left, const auto& right) {
                    return left.first < right.first;
                });
            active_pca.clear();
            active_pca.reserve(result.cross_seed_beam_size);
            for (std::size_t index = 0;
                 index < result.cross_seed_beam_size; ++index) {
                active_pca.push_back(ranked[index].second);
            }
        }
        result.cross_seed_screening_queries = pca.size();
    }

    for (const std::size_t pca_index : active_pca) {
        HardState initial = close_from_pose(
            RigidTransform{pca[pca_index], {}},
            pca_index, 0, "hard");
        if (relaxation_mask == 0) {
            continue;
        }

        SmallIdSet<8> path_assignments;
        path_assignments.push_back(initial.fitted->id);
        if (beam_size == 1) {
            HardState parent = initial;
            for (std::size_t round = 0;; ++round) {
                ++result.relaxation_rounds;
                ++result.relaxation_expanded_states;
                SmallIdSet<8> candidate_assignments;
                std::optional<BeamCandidate> selected;
                const auto proposals = relaxed_poses(
                    x.points, y.points, y.axes,
                    parent.fitted->pose.rotation, relaxation_mask,
                    *relaxation_workspace, selected_relaxation_kernel);
                for (const RelaxedPose& proposal : proposals) {
                    const std::size_t trace_index =
                        result.relaxation_trace.size();
                    HardState candidate = evaluate_relaxation(
                        proposal, parent, pca_index, round);
                    const bool in_path =
                        path_assignments.contains(candidate.fitted->id);
                    const bool duplicate_candidate =
                        candidate_assignments.contains(candidate.fitted->id);
                    if (candidate.fitted->loss < parent.fitted->loss &&
                        !in_path && !duplicate_candidate) {
                        candidate_assignments.push_back(candidate.fitted->id);
                        BeamCandidate eligible{
                            std::move(candidate), trace_index,
                            proposal.source, parent.fitted->loss};
                        if (!selected || eligible.state.fitted->loss <
                                selected->state.fitted->loss) {
                            selected = std::move(eligible);
                        }
                    }
                }
                if (!selected) {
                    break;
                }
                result.relaxation_trace[selected->trace_index].accepted = true;
                ++result.relaxation_accepted;
                HardState closed = close_from_pose(
                    selected->state.fitted->pose, pca_index, round + 1,
                    selected->source);
                if (closed.fitted->loss >= selected->parent_loss ||
                    path_assignments.contains(closed.fitted->id)) {
                    break;
                }
                path_assignments.push_back(closed.fitted->id);
                parent = closed;
            }
            continue;
        }

        std::vector<HardState> beam{initial};
        for (std::size_t round = 0;; ++round) {
            ++result.relaxation_rounds;
            std::vector<BeamCandidate> candidates;
            candidates.reserve(beam.size() * 4);
            SmallIdSet<8> candidate_assignments;
            for (const HardState& parent : beam) {
                ++result.relaxation_expanded_states;
                const auto proposals = relaxed_poses(
                    x.points, y.points, y.axes,
                    parent.fitted->pose.rotation, relaxation_mask,
                    *relaxation_workspace, selected_relaxation_kernel);
                for (const RelaxedPose& proposal : proposals) {
                    const std::size_t trace_index =
                        result.relaxation_trace.size();
                    HardState candidate = evaluate_relaxation(
                        proposal, parent, pca_index, round);
                    const bool in_path =
                        path_assignments.contains(candidate.fitted->id);
                    const bool duplicate_candidate =
                        candidate_assignments.contains(candidate.fitted->id);
                    if (candidate.fitted->loss < parent.fitted->loss &&
                        !in_path && !duplicate_candidate) {
                        candidate_assignments.push_back(candidate.fitted->id);
                        candidates.push_back(BeamCandidate{
                            std::move(candidate), trace_index,
                            proposal.source, parent.fitted->loss});
                    }
                }
            }
            if (candidates.empty()) {
                break;
            }

            std::stable_sort(
                candidates.begin(), candidates.end(),
                [](const BeamCandidate& left, const BeamCandidate& right) {
                    return left.state.fitted->loss < right.state.fitted->loss;
                });
            const std::size_t selected_count =
                std::min(beam_size, candidates.size());
            std::vector<HardState> next_beam;
            next_beam.reserve(selected_count);
            for (std::size_t index = 0; index < selected_count; ++index) {
                BeamCandidate& selected = candidates[index];
                result.relaxation_trace[selected.trace_index].accepted = true;
                ++result.relaxation_accepted;
                HardState closed = close_from_pose(
                    selected.state.fitted->pose, pca_index, round + 1,
                    selected.source);
                const bool new_path_assignment =
                    !path_assignments.contains(closed.fitted->id);
                if (closed.fitted->loss < selected.parent_loss &&
                    new_path_assignment) {
                    path_assignments.push_back(closed.fitted->id);
                    next_beam.push_back(std::move(closed));
                }
            }
            if (next_beam.empty()) {
                break;
            }
            std::stable_sort(
                next_beam.begin(), next_beam.end(),
                [](const HardState& left, const HardState& right) {
                    return left.fitted->loss < right.fitted->loss;
                });
            beam = std::move(next_beam);
        }
    }

    if (profile_seed) {
        const auto feature_start = SearchClock::now();
        prepare_axes(x);
        const Initialization initialization;
        x.profiles = profiles(x, initialization.profile_quantiles);
        y.profiles = profiles(y, initialization.profile_quantiles);
        result.profile_feature_ns = search_ns(feature_start);
        const RigidTransform profile = initial_transform(
            x, y, initialization, workspace,
            &result.profile_cost_ns,
            &result.profile_solve_ns,
            &result.profile_fit_ns,
            matched_count);
        close_from_pose(profile, pca.size(), 0, "profile");
    }

    result.unique_rotations = rotation_queries.size();
    result.unique_assignments = fits.size();
    result.best.transform = best->fitted->pose;
    result.best.assignment = *best->assignment;
    result.best.rmsd = std::sqrt(best->fitted->loss);
    result.best.loss = best->fitted->loss;
    restore_translation(result.best.transform, x.mean, y.mean);
    result.total_ns = search_ns(start);
    return result;
}

RMSDSearchResult search_rmsd(
    const double* source, std::size_t source_count,
    const double* target, std::size_t target_count,
    std::size_t matched_count,
    std::uint32_t relaxation_mask, std::size_t beam_size,
    bool profile_seed, std::size_t pca_seed_count,
    std::size_t cross_seed_beam_size) {
    SearchProblem problem = prepare_search_problem(
        source, source_count, target, target_count);
    return search_rmsd_prepared(
        problem.source, problem.target, matched_count,
        relaxation_mask, beam_size, profile_seed,
        pca_seed_count, cross_seed_beam_size);
}

}  // namespace pocketregister_native::detail
