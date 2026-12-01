#include "rigid_fit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace pocketregister_native {
namespace {

using Quat = std::array<double, 4>;
using Mat4 = std::array<Quat, 4>;

// Diagonalize a scaled symmetric matrix using maximum-pivot Jacobi rotations.
template <bool track_vectors, std::size_t size>
auto diagonalize(std::array<std::array<double, size>, size>& matrix) {
    std::array<std::array<double, size>, size> vectors{};
    if constexpr (track_vectors) {
        for (std::size_t axis = 0; axis < size; ++axis) {
            vectors[axis][axis] = 1;
        }
    }
    constexpr double tolerance = 8 * std::numeric_limits<double>::epsilon();
    for (int step = 0; step < 96; ++step) {
        std::size_t p = 0;
        std::size_t q = 1;
        double largest = 0;
        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = row + 1; col < size; ++col) {
                const double magnitude = std::abs(matrix[row][col]);
                if (magnitude > largest) {
                    largest = magnitude;
                    p = row;
                    q = col;
                }
            }
        }
        if (largest <= tolerance) {
            break;
        }

        const double off_diagonal = matrix[p][q];
        const double tau = (matrix[q][q] - matrix[p][p]) / (2 * off_diagonal);
        const double tangent = std::copysign(1 / (std::abs(tau) + std::hypot(1, tau)), tau);
        const double cosine = 1 / std::hypot(1, tangent);
        const double sine = tangent * cosine;
        for (std::size_t axis = 0; axis < size; ++axis) {
            if (axis != p && axis != q) {
                const double left = matrix[axis][p];
                const double right = matrix[axis][q];
                matrix[axis][p] = matrix[p][axis] = cosine * left - sine * right;
                matrix[axis][q] = matrix[q][axis] = sine * left + cosine * right;
            }
            if constexpr (track_vectors) {
                const double left = vectors[axis][p];
                const double right = vectors[axis][q];
                vectors[axis][p] = cosine * left - sine * right;
                vectors[axis][q] = sine * left + cosine * right;
            }
        }
        matrix[p][p] -= tangent * off_diagonal;
        matrix[q][q] += tangent * off_diagonal;
        matrix[p][q] = matrix[q][p] = 0;
    }
    return vectors;
}

Quat largest_eigenvector(Mat4 matrix) {
    const auto vectors = diagonalize<true>(matrix);
    int column = 0;
    for (int axis = 1; axis < 4; ++axis) {
        if (matrix[axis][axis] > matrix[column][column]) {
            column = axis;
        }
    }
    Quat quaternion{};
    double norm_squared = 0;
    for (int axis = 0; axis < 4; ++axis) {
        quaternion[axis] = vectors[axis][column];
        norm_squared += quaternion[axis] * quaternion[axis];
    }
    for (double& value : quaternion) {
        value /= std::sqrt(norm_squared);
    }
    return quaternion;
}

Mat4 horn_matrix(Mat3 covariance, double scale) {
    for (Vec3& row : covariance) {
        for (double& value : row) {
            value /= scale;
        }
    }
    const auto& [a, b, c] = covariance[0];
    const auto& [d, e, f] = covariance[1];
    const auto& [g, h, i] = covariance[2];
    // The unit quaternion q maximizes trace(R(q) * covariance) = q^T K q.
    return {{
        {a + e + i, f - h, g - c, b - d},
        {f - h, a - e - i, b + d, c + g},
        {g - c, b + d, e - a - i, f + h},
        {b - d, c + g, f + h, i - a - e},
    }};
}

Mat3 rotation_from_covariance(const Mat3& covariance, double scale) {
    const auto [w, x, y, z] = largest_eigenvector(horn_matrix(covariance, scale));
    return {{
        {1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)},
        {2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)},
        {2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)},
    }};
}

}  // namespace

bool is_finite(const Vec3& point) {
    return std::all_of(point.begin(), point.end(), [](double value) { return std::isfinite(value); });
}

std::optional<Mat3> fit_rotation(const Mat3& cross_moment) {
    double scale = 0;
    for (const auto& row : cross_moment) {
        if (!is_finite(row)) {
            return std::nullopt;
        }
        for (double value : row) {
            scale = std::max(scale, std::abs(value));
        }
    }
    return scale == 0 ? RigidTransform{}.rotation : rotation_from_covariance(cross_moment, scale);
}

std::optional<Mat3> principal_axes(Mat3 covariance) {
    double scale = 0;
    for (const auto& row : covariance) {
        if (!is_finite(row)) {
            return std::nullopt;
        }
        for (double value : row) {
            scale = std::max(scale, std::abs(value));
        }
    }
    if (scale == 0) {
        return std::nullopt;
    }
    for (auto& row : covariance) {
        for (auto& value : row) {
            value /= scale;
        }
    }
    const Mat3 vectors = diagonalize<true>(covariance);
    std::array<int, 3> order{0, 1, 2};
    std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
        return covariance[left][left] > covariance[right][right];
    });
    constexpr double tolerance = 64 * std::numeric_limits<double>::epsilon();
    for (int axis = 1; axis < 3; ++axis) {
        if (covariance[order[axis - 1]][order[axis - 1]] - covariance[order[axis]][order[axis]] <= tolerance) {
            return std::nullopt;
        }
    }
    Mat3 axes{};
    for (int col = 0; col < 2; ++col) {
        int pivot = 0;
        for (int row = 1; row < 3; ++row) {
            if (std::abs(vectors[row][order[col]]) > std::abs(vectors[pivot][order[col]])) {
                pivot = row;
            }
        }
        const double sign = std::copysign(1.0, vectors[pivot][order[col]]);
        for (int row = 0; row < 3; ++row) {
            axes[row][col] = sign * vectors[row][order[col]];
        }
    }
    for (int row = 0; row < 3; ++row) {
        const int a = (row + 1) % 3;
        const int b = (row + 2) % 3;
        axes[row][2] = axes[a][0] * axes[b][1] - axes[b][0] * axes[a][1];
    }
    return axes;
}

Mat3 FitMoments::covariance(const Vec3& target_mean) const {
    Mat3 centered = cross_;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            centered[row][col] -= source_sum_[row] * target_mean[col];
        }
    }
    return centered;
}

std::optional<RigidTransform> FitMoments::fit(const Mat3& fallback_rotation) const {
    if (!(mass_ > 0) || !std::isfinite(mass_)) {
        return std::nullopt;
    }
    Vec3 source_mean{};
    Vec3 target_mean{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        source_mean[axis] = source_sum_[axis] / mass_;
        target_mean[axis] = target_sum_[axis] / mass_;
    }
    const Mat3 centered = covariance(target_mean);
    double scale = 0;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            const double value = centered[row][col];
            if (!std::isfinite(value)) {
                return std::nullopt;
            }
            scale = std::max(scale, std::abs(value));
        }
    }
    RigidTransform pose;
    pose.rotation = scale == 0 ? fallback_rotation : rotation_from_covariance(centered, scale);
    const Vec3 rotated_mean = rotate(pose.rotation, source_mean);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        pose.translation[axis] = target_mean[axis] - rotated_mean[axis];
    }
    if (!is_finite(pose.translation)) {
        return std::nullopt;
    }
    return pose;
}

}  // namespace pocketregister_native
