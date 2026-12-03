#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace pocketregister_native {

inline constexpr std::size_t unmatched_index =
    std::numeric_limits<std::size_t>::max();

inline std::size_t assignment_cardinality(
    std::span<const std::size_t> assignment) {
    std::size_t count = 0;
    for (const std::size_t column : assignment) {
        count += column != unmatched_index;
    }
    return count;
}

enum class ObjectiveKind { rmsd, tm };

using Point3 = std::array<float, 3>;
using Vec3 = std::array<double, 3>;
using Mat3 = std::array<Vec3, 3>;

struct RigidTransform {
    Mat3 rotation{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    Vec3 translation{};
    bool operator==(const RigidTransform&) const = default;
};

struct Objective {
    ObjectiveKind kind = ObjectiveKind::rmsd;
    std::optional<double> d0;
};

struct AlignmentOptions {
    int tm_mm_iterations = 8;
    double mm_tolerance = 1e-8;
};

struct Alignment {
    RigidTransform transform;
    std::vector<std::size_t> assignment;
    double rmsd = 0;
    std::optional<double> tm_score;
    double loss = 0;
};

struct AlignmentRun {
    Alignment best;
    std::size_t unique_assignments = 0;
    std::size_t steps = 0;
    std::int64_t total_ns = 0;
};

using RMSDAlignmentRun = AlignmentRun;

}  // namespace pocketregister_native
