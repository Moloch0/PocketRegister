#pragma once

#include "cloud.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace pocketregister_native::detail {

inline double cloud_radius(const Cloud& points) {
    double radius = 0;
    for (const auto& point : points) {
        radius = std::max(radius, std::hypot(point[0], point[1], point[2]));
    }
    return radius;
}

inline Mat3 rotation_from_chart(const std::array<double, 4>& coordinates) {
    const auto [w, x, y, z] = coordinates;
    const double scale = 2 / (w*w + x*x + y*y + z*z);
    return {{
        {1-scale*(y*y+z*z), scale*(x*y-w*z), scale*(x*z+w*y)},
        {scale*(x*y+w*z), 1-scale*(x*x+z*z), scale*(y*z-w*x)},
        {scale*(x*z-w*y), scale*(y*z+w*x), 1-scale*(x*x+y*y)}
    }};
}

}  // namespace pocketregister_native::detail
