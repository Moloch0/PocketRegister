#pragma once

#include "alignment.hpp"
#include "alignment_search.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace pocketregister_native::detail {

using SearchClock = std::chrono::steady_clock;

inline std::int64_t search_ns(SearchClock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(SearchClock::now() - start).count();
}

inline void accumulate_cross(Mat3& cross, const Vec3& x, const Vec3& y, double mass) {
    for (std::size_t i = 0; i < 3; ++i) {
        const double weighted_x = mass * x[i];
        for (std::size_t j = 0; j < 3; ++j) {
            cross[i][j] += weighted_x * y[j];
        }
    }
}

struct PCAFrames {
    Mat3 source;
    Mat3 target;
};

inline std::optional<PCAFrames> ordered_pca_frames(
    const Cloud& source, const Cloud& target) {
    Mat3 source_cov{}, target_cov{};
    const double source_mass = 1.0 / source.size();
    for (std::size_t i = 0; i < source.size(); ++i) {
        accumulate_cross(source_cov, source[i], source[i], source_mass);
    }
    const double target_mass = 1.0 / target.size();
    for (std::size_t i = 0; i < target.size(); ++i) {
        accumulate_cross(target_cov, target[i], target[i], target_mass);
    }
    // Symmetrize before the eigensolver: weighted products can round differently.
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            source_cov[j][i] = source_cov[i][j];
            target_cov[j][i] = target_cov[i][j];
        }
    }
    const auto x = principal_axes(source_cov);
    const auto y = principal_axes(target_cov);
    if (!x || !y) {
        return std::nullopt;
    }
    return PCAFrames{*x, *y};
}

inline std::optional<PCAFrames> ordered_pca_frames(
    const PreparedCloud& source, const PreparedCloud& target) {
    if (source.pca_axes && target.pca_axes) {
        return PCAFrames{*source.pca_axes, *target.pca_axes};
    }
    return ordered_pca_frames(source.points, target.points);
}

inline std::optional<std::array<Mat3, 4>> proper_sign_pca_rotations(
    const Cloud& source, const Cloud& target) {
    const auto frames = ordered_pca_frames(source, target);
    if (!frames) {
        return std::nullopt;
    }
    std::array<Mat3, 4> rotations;
    for (int signs = 0; signs < 4; ++signs) {
        const int s0 = signs & 1 ? -1 : 1;
        const int s1 = signs & 2 ? -1 : 1;
        const std::array<int, 3> sign{s0, s1, s0 * s1};
        Mat3 rotation{};
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                for (int axis = 0; axis < 3; ++axis) {
                    rotation[row][col] += sign[axis] *
                        frames->target[row][axis] *
                        frames->source[col][axis];
                }
            }
        }
        rotations[signs] = rotation;
    }
    return rotations;
}

inline std::optional<std::array<Mat3, 4>> proper_sign_pca_rotations(
    const PreparedCloud& source, const PreparedCloud& target) {
    const auto frames = ordered_pca_frames(source, target);
    if (!frames) {
        return std::nullopt;
    }
    std::array<Mat3, 4> rotations;
    for (int signs = 0; signs < 4; ++signs) {
        const int s0 = signs & 1 ? -1 : 1;
        const int s1 = signs & 2 ? -1 : 1;
        const std::array<int, 3> sign{s0, s1, s0 * s1};
        Mat3 rotation{};
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                for (int axis = 0; axis < 3; ++axis) {
                    rotation[row][col] += sign[axis] *
                        frames->target[row][axis] *
                        frames->source[col][axis];
                }
            }
        }
        rotations[signs] = rotation;
    }
    return rotations;
}

struct AssignmentHash {
    std::size_t operator()(const std::vector<std::size_t>& assignment) const {
        std::uint64_t hash = 14695981039346656037ULL;
        for (const auto index : assignment) {
            hash = (hash ^ index) * 1099511628211ULL;
        }
        return hash;
    }
};

inline std::uint64_t transform_key(const Mat3& rotation) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const auto& row : rotation) {
        for (double value : row) {
            hash = (hash ^ std::bit_cast<std::uint64_t>(value == 0 ? 0.0 : value)) * 1099511628211ULL;
        }
    }
    return hash;
}

inline std::uint64_t transform_key(const RigidTransform& transform) {
    std::uint64_t hash = transform_key(transform.rotation);
    for (double value : transform.translation) {
        hash = (hash ^ std::bit_cast<std::uint64_t>(value == 0 ? 0.0 : value)) *
               1099511628211ULL;
    }
    return hash;
}

template <typename TransformType>
struct TransformHash {
    std::size_t operator()(const TransformType& transform) const {
        return static_cast<std::size_t>(transform_key(transform));
    }
};

template <>
struct TransformHash<Mat3> {
    std::size_t operator()(const Mat3& rotation) const {
        return static_cast<std::size_t>(transform_key(rotation));
    }
};

struct SearchProblem {
    PreparedCloud source;
    PreparedCloud target;
};

inline SearchProblem prepare_search_problem(
    const double* source, std::size_t source_count,
    const double* target, std::size_t target_count) {
    if (source_count == 0 || target_count == 0) {
        throw std::invalid_argument("alignment requires at least one point in each cloud");
    }
    if (source_count > target_count) {
        throw std::invalid_argument(
            "alignment search requires source count not to exceed target count");
    }
    if (target_count > std::vector<double>().max_size() / source_count) {
        throw std::length_error("alignment point count is too large for dense matching");
    }
    const bool build_target_axes = source_count > 1 && target_count > 1;
    SearchProblem problem{
        center(source, source_count),
        center(target, target_count, build_target_axes)};
    return problem;
}

}  // namespace pocketregister_native::detail

