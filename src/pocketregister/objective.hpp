#pragma once

#include "types.hpp"

#include <algorithm>
#include <limits>

namespace pocketregister_native::detail {

inline constexpr double infinity = std::numeric_limits<double>::infinity();

class Loss {
public:
    static constexpr Loss rmsd() { return Loss(infinity); }
    static constexpr Loss tm(double scale) { return Loss(scale * scale); }

    bool is_rmsd() const { return scale_squared_ == infinity; }
    double scale_squared() const { return scale_squared_; }
    bool uses_half_sum() const { return use_half_sum(); }
    bool operator==(const Loss&) const = default;

    inline double score(double squared_distance) const {
        if (use_half_sum()) {
            const double half_scale = scale_squared_ * 0.5;
            return half_scale / (half_scale + squared_distance * 0.5);
        }
        if (squared_distance <= scale_squared_) {
            return 1 / (1 + squared_distance / scale_squared_);
        }
        const double ratio = scale_squared_ / squared_distance;
        return ratio / (1 + ratio);
    }

    inline double cost(double squared_distance) const {
        if (is_rmsd()) return squared_distance;
        const double lesser = std::min(squared_distance, scale_squared_);
        const double greater = std::max(squared_distance, scale_squared_);
        if (use_half_sum()) {
            const double half_greater = greater * 0.5;
            return lesser * (half_greater / (half_greater + lesser * 0.5));
        }
        return lesser / (1 + lesser / greater);
    }

    inline double weight(double squared_distance) const {
        const double value = is_rmsd() ? 1 : score(squared_distance);
        return value * value;
    }

private:
    explicit constexpr Loss(double scale_squared)
        : scale_squared_(scale_squared) {}

    inline bool use_half_sum() const {
        return scale_squared_ >= 2 * std::numeric_limits<double>::min();
    }
    double scale_squared_;
};

bool positive_finite(double value);
void validate_objective(const Objective& config);

}  // namespace pocketregister_native::detail
