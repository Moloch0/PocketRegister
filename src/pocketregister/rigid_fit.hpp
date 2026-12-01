#pragma once

#include "types.hpp"

#include <optional>

namespace pocketregister_native {

inline Vec3 rotate(const Mat3& rotation, const Vec3& point) {
    Vec3 rotated{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const Vec3& row = rotation[axis];
        rotated[axis] = row[0] * point[0] +
            row[1] * point[1] + row[2] * point[2];
    }
    return rotated;
}

inline Vec3 transform(const RigidTransform& pose, const Vec3& point) {
    Vec3 transformed = rotate(pose.rotation, point);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        transformed[axis] += pose.translation[axis];
    }
    return transformed;
}
bool is_finite(const Vec3& point);
std::optional<Mat3> fit_rotation(const Mat3& cross_moment);
std::optional<Mat3> principal_axes(Mat3 covariance);

inline double squared_distance(const Vec3& source, const Vec3& target) {
    const double dx = source[0] - target[0];
    const double dy = source[1] - target[1];
    const double dz = source[2] - target[2];
    return dx * dx + dy * dy + dz * dz;
}

class FitMoments {
public:
    void add(const Vec3& source, const Vec3& target, double weight) {
        mass_ += weight;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const double weighted_source = weight * source[axis];
            source_sum_[axis] += weighted_source;
            target_sum_[axis] += weight * target[axis];
            for (std::size_t col = 0; col < 3; ++col) {
                cross_[axis][col] += weighted_source * target[col];
            }
        }
    }

    void add_row(const Vec3& source, const Vec3& weighted_target, double weight) {
        mass_ += weight;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            source_sum_[axis] += weight * source[axis];
            target_sum_[axis] += weighted_target[axis];
            for (std::size_t col = 0; col < 3; ++col) {
                cross_[axis][col] += source[axis] * weighted_target[col];
            }
        }
    }

    std::optional<RigidTransform> fit(const Mat3& fallback_rotation) const;

private:
    Mat3 covariance(const Vec3& target_mean) const;
    double mass_ = 0;
    Vec3 source_sum_{};
    Vec3 target_sum_{};
    Mat3 cross_{};
};

}  // namespace pocketregister_native
