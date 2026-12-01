#include "transport.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
#include <immintrin.h>
#endif

namespace pocketregister_native {
namespace {

constexpr double kernel_cutoff = -650;

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
// The shifted inputs are nonpositive. Range reduction confines the Taylor
// polynomial to [-log(2)/2, log(2)/2], where the degree-13 remainder is below
// double rounding error. The cutoff keeps the powers of two in normal range.
__attribute__((target("avx2,fma")))
__m256d kernel_exp(__m256d exponent) {
    const auto keep = _mm256_cmp_pd(exponent, _mm256_set1_pd(kernel_cutoff), _CMP_GE_OQ);
    const auto x = _mm256_and_pd(exponent, keep);
    const auto n = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(0x1.71547652b82fep+0)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const auto high = _mm256_fnmadd_pd(n, _mm256_set1_pd(6.93147180369123816490e-1), x);
    const auto r = _mm256_fnmadd_pd(n, _mm256_set1_pd(1.90821492927058770002e-10), high);
    const auto r2 = _mm256_mul_pd(r, r);
    const auto r4 = _mm256_mul_pd(r2, r2);
    const auto r8 = _mm256_mul_pd(r4, r4);

    const auto p01 = _mm256_add_pd(_mm256_set1_pd(1), r);
    const auto p23 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 6), _mm256_set1_pd(1.0 / 2));
    const auto p45 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 120), _mm256_set1_pd(1.0 / 24));
    const auto p67 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 5040), _mm256_set1_pd(1.0 / 720));
    const auto p89 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 362880), _mm256_set1_pd(1.0 / 40320));
    const auto p10_11 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 39916800),
                                       _mm256_set1_pd(1.0 / 3628800));
    const auto p12_13 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 6227020800.0),
                                       _mm256_set1_pd(1.0 / 479001600));

    const auto lower = _mm256_fmadd_pd(r4, _mm256_fmadd_pd(r2, p67, p45),
                                      _mm256_fmadd_pd(r2, p23, p01));
    const auto upper = _mm256_fmadd_pd(r4, p12_13, _mm256_fmadd_pd(r2, p10_11, p89));
    const auto reduced_exp = _mm256_fmadd_pd(r8, upper, lower);
    const auto biased = _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(n)),
                                        _mm256_set1_epi64x(1023));
    const auto power = _mm256_castsi256_pd(_mm256_slli_epi64(biased, 52));
    return _mm256_and_pd(_mm256_mul_pd(reduced_exp, power), keep);
}

__attribute__((target("avx2")))
double horizontal_sum(__m256d first, __m256d second) {
    const auto lanes = _mm256_add_pd(first, second);
    const auto halves = _mm_add_pd(_mm256_castpd256_pd128(lanes), _mm256_extractf128_pd(lanes, 1));
    return _mm_cvtsd_f64(_mm_add_sd(halves, _mm_unpackhi_pd(halves, halves)));
}

__attribute__((target("avx2,fma")))
__m256d kernel_block(const double* costs, const double* potentials,
                     __m256d row_max, __m256d inverse_temperature) {
    const auto shifted = _mm256_sub_pd(
        _mm256_sub_pd(_mm256_loadu_pd(potentials), _mm256_loadu_pd(costs)), row_max);
    return kernel_exp(_mm256_mul_pd(shifted, inverse_temperature));
}

__attribute__((target("avx2,fma")))
double fill_kernel_avx2(const double* costs, const double* potentials, double* kernel,
                        std::size_t count, double maximum, double inverse_epsilon) {
    const auto row_max = _mm256_set1_pd(maximum);
    const auto inverse_temperature = _mm256_set1_pd(inverse_epsilon);
    auto first = _mm256_setzero_pd();
    auto second = _mm256_setzero_pd();
    std::size_t col = 0;
    for (; count - col >= 8; col += 8) {
        const auto left = kernel_block(costs + col, potentials + col, row_max, inverse_temperature);
        const auto right = kernel_block(costs + col + 4, potentials + col + 4, row_max, inverse_temperature);
        _mm256_storeu_pd(kernel + col, left);
        _mm256_storeu_pd(kernel + col + 4, right);
        first = _mm256_add_pd(first, left);
        second = _mm256_add_pd(second, right);
    }
    if (count - col >= 4) {
        const auto values = kernel_block(costs + col, potentials + col, row_max, inverse_temperature);
        _mm256_storeu_pd(kernel + col, values);
        first = _mm256_add_pd(first, values);
        col += 4;
    }
    double sum = horizontal_sum(first, second);
    for (; col < count; ++col) {
        const double exponent = ((potentials[col] - costs[col]) - maximum) * inverse_epsilon;
        kernel[col] = exponent >= kernel_cutoff ? std::exp(exponent) : 0;
        sum += kernel[col];
    }
    return sum;
}

__attribute__((target("avx2")))
void multiply_rows_avx2(const double* kernel, const double* scales, double* sums,
                        std::size_t count) {
    for (std::size_t row = 0; row < count; ++row) {
        const double* values = kernel + row * count;
        auto first = _mm256_setzero_pd();
        auto second = _mm256_setzero_pd();
        std::size_t col = 0;
        for (; count - col >= 8; col += 8) {
            first = _mm256_add_pd(first, _mm256_mul_pd(_mm256_loadu_pd(values + col),
                                                       _mm256_loadu_pd(scales + col)));
            second = _mm256_add_pd(second, _mm256_mul_pd(_mm256_loadu_pd(values + col + 4),
                                                         _mm256_loadu_pd(scales + col + 4)));
        }
        if (count - col >= 4) {
            first = _mm256_add_pd(first, _mm256_mul_pd(_mm256_loadu_pd(values + col),
                                                       _mm256_loadu_pd(scales + col)));
            col += 4;
        }
        double sum = horizontal_sum(first, second);
        for (; col < count; ++col) {
            sum += values[col] * scales[col];
        }
        sums[row] = sum;
    }
}

// Process four source rows together so each output block is loaded and stored
// once. Keep the original addition order within each output column.
__attribute__((target("avx2")))
void multiply_column_block_avx2(const double* kernel, const double* scales,
                                double* sums, std::size_t count) {
    const auto scale0 = _mm256_set1_pd(scales[0]);
    const auto scale1 = _mm256_set1_pd(scales[1]);
    const auto scale2 = _mm256_set1_pd(scales[2]);
    const auto scale3 = _mm256_set1_pd(scales[3]);
    std::size_t col = 0;
    for (; count - col >= 4; col += 4) {
        auto sum = _mm256_loadu_pd(sums + col);
        sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_loadu_pd(kernel + col), scale0));
        sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_loadu_pd(kernel + count + col), scale1));
        sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_loadu_pd(kernel + 2 * count + col), scale2));
        sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_loadu_pd(kernel + 3 * count + col), scale3));
        _mm256_storeu_pd(sums + col, sum);
    }
    for (; col < count; ++col) {
        for (std::size_t row = 0; row < 4; ++row) {
            sums[col] += kernel[row * count + col] * scales[row];
        }
    }
}
#endif

}  // namespace

ScaledPlanRow Sinkhorn::scaled_row(std::size_t row) const {
    return {
        kernel_.data() + row * row_scale_.size(), column_scale_.data(), column_entropy_.data(),
        column_reference_.data(), row_scale_[row], row_max_[row], row_entropy_[row], epsilon_,
    };
}

const double* Sinkhorn::materialize_log_row(std::size_t row, const double* costs, double& entropy) {
    const std::size_t count = row_scale_.size();
    double* plan = kernel_.data() + row * count;
    const double* scales = column_scale_.data();
    const double* log_column_scale = column_entropy_.data();
    const double potential = row_potential_[row];
    const double* maxima = column_max_.data();
    double row_entropy = 0;
    for (std::size_t col = 0; col < count; ++col) {
        const double shifted = (potential - costs[col]) - maxima[col];
        const double mass = std::exp(shifted / epsilon_) * scales[col];
        plan[col] = mass;
        if (mass != 0) {
            row_entropy += mass * ((shifted + log_column_scale[col]) - epsilon_);
        }
    }
    entropy += row_entropy;
    return plan;
}

void Sinkhorn::resize(std::size_t count) {
    row_potential_.resize(count);
    column_potential_.resize(count);
    row_scale_.resize(count);
    column_scale_.resize(count);
    row_sum_.resize(count);
    row_max_.resize(count);
    row_entropy_.resize(count);
    column_reference_.resize(count);
    column_entropy_.resize(count);
    column_max_.resize(count);
    column_work_.resize(count);
    // The active square is fully regenerated for each pose.
    if (kernel_.size() < count * count) {
        kernel_.resize(count * count);
    }
}

void Sinkhorn::reset() {
    std::fill(column_potential_.begin(), column_potential_.end(), 0);
}

SinkhornResult Sinkhorn::solve(const CostBuffer& costs,
                               const TransportRefinement& config) {
    epsilon_ = config.epsilon;
    const int iterations = config.sinkhorn_iterations;
    const double tolerance = config.marginal_tolerance;
    scaled_ = false;
    if (auto result = solve_scaled(costs, iterations, tolerance)) {
        scaled_ = true;
        return *result;
    }

    // One stable sweep can absorb an extreme initial column imbalance into
    // the dual potentials, which serve as the origin for the next kernel.
    auto first = solve_log(costs, 1, tolerance);
    if (iterations == 1 || !first.marginal_error || *first.marginal_error <= tolerance) {
        return first;
    }
    if (auto result = solve_scaled(costs, iterations - 1, tolerance)) {
        scaled_ = true;
        ++result->iterations;
        return *result;
    }
    auto result = solve_log(costs, iterations - 1, tolerance);
    ++result.iterations;
    return result;
}

void Sinkhorn::multiply_rows() {
    const std::size_t count = row_scale_.size();
    const double* scales = column_scale_.data();
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
    if (count >= 8 && __builtin_cpu_supports("avx2")) {
        multiply_rows_avx2(kernel_.data(), scales, row_sum_.data(), count);
        return;
    }
#endif
    for (std::size_t row = 0; row < count; ++row) {
        const double* values = kernel_.data() + row * count;
        double sum = 0;
#pragma omp simd reduction(+:sum)
        for (std::size_t col = 0; col < count; ++col) {
            sum += values[col] * scales[col];
        }
        row_sum_[row] = sum;
    }
}

void Sinkhorn::multiply_columns() {
    const std::size_t count = row_scale_.size();
    std::fill(column_work_.begin(), column_work_.end(), 0);
    std::size_t row = 0;
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
    if (count >= 8 && __builtin_cpu_supports("avx2")) {
        for (; count - row >= 4; row += 4) {
            multiply_column_block_avx2(kernel_.data() + row * count, row_scale_.data() + row,
                                       column_work_.data(), count);
        }
    }
#endif
    for (; row < count; ++row) {
        const double* values = kernel_.data() + row * count;
        const double scale = row_scale_[row];
#pragma omp simd
        for (std::size_t col = 0; col < count; ++col) {
            column_work_[col] += values[col] * scale;
        }
    }
}

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
__attribute__((target_clones("avx2", "default")))
#endif
std::optional<SinkhornResult> Sinkhorn::solve_scaled(
    const CostBuffer& costs, int iterations, double tolerance) {
    const std::size_t count = row_scale_.size();
    const double mass = 1.0 / static_cast<double>(count);
    // These bounds leave ample headroom for scaling products in binary64. A
    // kernel entry below exp(-650) has negligible mass even at both upper bounds.
    constexpr double lower_scale = 1e-100;
    constexpr double upper_scale = 1e100;
    const auto safe_scale = [](double value) {
        return value >= lower_scale && value <= upper_scale;
    };
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
    const double inverse_epsilon = 1 / epsilon_;
    const bool vector_exp = std::isnormal(inverse_epsilon) &&
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    std::fill(column_scale_.begin(), column_scale_.end(), 1);
    for (std::size_t row = 0; row < count; ++row) {
        const double* row_costs = costs.data() + row * count;
        double* row_kernel = kernel_.data() + row * count;
        // Use the warm-start column dual as an offset. A constant row
        // shift is absorbed by the next row scaling.
        const double* potentials = column_potential_.data();
        double maximum = -std::numeric_limits<double>::infinity();
#pragma omp simd reduction(max:maximum)
        for (std::size_t col = 0; col < count; ++col) {
            maximum = std::max(maximum, potentials[col] - row_costs[col]);
        }
        row_max_[row] = maximum;
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__ELF__)
        if (vector_exp) {
            row_sum_[row] = fill_kernel_avx2(row_costs, potentials, row_kernel,
                                            count, maximum, inverse_epsilon);
            continue;
        }
#endif
        double sum = 0;
        for (std::size_t col = 0; col < count; ++col) {
            const double shifted = (potentials[col] - row_costs[col]) - maximum;
            const double exponent = shifted / epsilon_;
            row_kernel[col] = exponent >= kernel_cutoff ? std::exp(exponent) : 0;
            sum += row_kernel[col];
        }
        row_sum_[row] = sum;
    }

    SinkhornResult result;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        ++result.iterations;
        for (std::size_t row = 0; row < count; ++row) {
            const double scale = mass / row_sum_[row];
            if (!safe_scale(scale)) {
                return std::nullopt;
            }
            row_scale_[row] = scale;
        }
        multiply_columns();
        double error = 0;
        for (std::size_t col = 0; col < count; ++col) {
            const double scale = mass / column_work_[col];
            if (!safe_scale(scale)) {
                return std::nullopt;
            }
            column_scale_[col] = scale;
            error += std::abs(scale * column_work_[col] - mass);
        }
        // The next row product also measures the current row marginal error.
        multiply_rows();
        for (std::size_t row = 0; row < count; ++row) {
            error += std::abs(row_scale_[row] * row_sum_[row] - mass);
        }
        result.marginal_error = error;
        if (error <= tolerance) {
            break;
        }
    }

    for (std::size_t axis = 0; axis < count; ++axis) {
        row_entropy_[axis] = epsilon_ * std::log(row_scale_[axis]);
        column_entropy_[axis] = epsilon_ * std::log(column_scale_[axis]);
        column_work_[axis] = column_potential_[axis] + column_entropy_[axis];
        if (!std::isfinite(row_entropy_[axis]) || !std::isfinite(column_work_[axis])) {
            return std::nullopt;
        }
    }
    column_potential_.swap(column_reference_);
    column_potential_.swap(column_work_);
    return result;
}

SinkhornResult Sinkhorn::solve_log(const CostBuffer& costs, int iterations,
                                   double tolerance) {
    const std::size_t count = row_scale_.size();
    const double mass = 1.0 / static_cast<double>(count);
    const double log_mass = std::log(mass);
    const double negative_infinity = -std::numeric_limits<double>::infinity();
    SinkhornResult result;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        ++result.iterations;
        result.marginal_error.reset();
        for (std::size_t row = 0; row < count; ++row) {
            const double* row_costs = costs.data() + row * count;
            double maximum = negative_infinity;
            for (std::size_t col = 0; col < count; ++col) {
                maximum = std::max(maximum, column_potential_[col] - row_costs[col]);
            }
            double sum = 0;
            for (std::size_t col = 0; col < count; ++col) {
                sum += std::exp(((column_potential_[col] - row_costs[col]) - maximum) / epsilon_);
            }
            row_potential_[row] = epsilon_ * (log_mass - std::log(sum)) - maximum;
            if (!std::isfinite(row_potential_[row])) {
                return result;
            }
        }

        std::fill(row_sum_.begin(), row_sum_.end(), 0);
        double error = 0;
        for (std::size_t col = 0; col < count; ++col) {
            double maximum = negative_infinity;
            for (std::size_t row = 0; row < count; ++row) {
                maximum = std::max(maximum, row_potential_[row] - costs[row * count + col]);
            }
            double sum = 0;
            for (std::size_t row = 0; row < count; ++row) {
                const double shifted = (row_potential_[row] - costs[row * count + col]) - maximum;
                column_work_[row] = std::exp(shifted / epsilon_);
                sum += column_work_[row];
            }
            column_max_[col] = maximum;
            column_entropy_[col] = epsilon_ * (log_mass - std::log(sum));
            column_potential_[col] = column_entropy_[col] - maximum;
            if (!std::isfinite(column_potential_[col])) {
                return result;
            }
            const double normalization = mass / sum;
            column_scale_[col] = normalization;
            double column_mass = 0;
            for (std::size_t row = 0; row < count; ++row) {
                const double value = column_work_[row] * normalization;
                row_sum_[row] += value;
                column_mass += value;
            }
            error += std::abs(column_mass - mass);
        }
        for (double row_mass : row_sum_) {
            error += std::abs(row_mass - mass);
        }
        result.marginal_error = error;
        if (error <= tolerance) {
            break;
        }
    }
    return result;
}

}  // namespace pocketregister_native
