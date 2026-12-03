#pragma once

#include "objective.hpp"
#include "workspace.hpp"

#include <array>
#include <optional>
#include <vector>

namespace pocketregister_native::detail {

inline constexpr std::size_t distance_profile_quantile_count = 8;

using Cloud = std::vector<Point3>;
using Axes = std::array<std::vector<float>, 3>;

struct PreparedCloud {
    Cloud points;
    Vec3 mean{};
    std::vector<float> distance_profiles;
    Axes axes;
    std::optional<Mat3> pca_axes;
};

struct AssignmentGridUpdate {
    bool valid = false;
    bool rebuilt = false;
};

struct PairGrid {
    std::vector<Vec3>& transformed;
    CostBuffer& costs;
    std::vector<AssignmentRowMinimum>& raw_row_minima;
    std::vector<AssignmentRowMinimum>& reduced_row_minima;
    std::optional<RigidTransform> cached_transform;
    std::optional<Loss> cached_loss;
    bool raw_row_minima_valid = false;
    std::size_t row_count = 0;
    std::size_t column_count = 0;

    PairGrid(
        MatchWorkspace& workspace, std::size_t row_count,
        std::size_t column_count);
    void remember(const RigidTransform& pose, Loss loss);
    AssignmentGridUpdate update_assignment(
        const Cloud& source, const Axes& target,
        const RigidTransform& pose, Loss loss,
        std::span<const double> column_potentials,
        bool reduced_minima);
};

PreparedCloud center(
    const float* data, std::size_t count,
    bool build_axes = false);
void prepare_axes(PreparedCloud& cloud);
void prepare_pca_axes(PreparedCloud& cloud);
void restore_translation(RigidTransform& pose, const Vec3& source_mean, const Vec3& target_mean);
std::vector<float> distance_profiles(
    const PreparedCloud& cloud,
    std::size_t quantiles = distance_profile_quantile_count);
RigidTransform distance_profile_seed(
    const PreparedCloud& source, const PreparedCloud& target,
    MatchWorkspace& workspace,
    std::size_t matched_count = 0);

bool evaluate_rmsd_costs(
    const Vec3& moved, const Axes& target, double* costs);
bool evaluate_assignment_costs(
    const Vec3& moved, const Axes& target, Loss loss, double* costs,
    AssignmentRowMinimum& raw_minimum,
    const double* column_potentials = nullptr,
    AssignmentRowMinimum* reduced_minimum = nullptr);
bool evaluate_alignment_assignment_row(
    const Point3& source, const Vec3& moved, const Axes& target,
    const Axes& inverse_target, std::size_t row, double* costs,
    std::size_t* nearest, double* first, double* second,
    const double* columns, AssignmentRowMinimum& minimum,
    bool seeded, bool cached);

}  // namespace pocketregister_native::detail
