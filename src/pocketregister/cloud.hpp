#pragma once

#include "objective.hpp"
#include "solver.hpp"
#include "workspace.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace pocketregister_native::detail {

using Cloud = std::vector<Vec3>;
using Axes = std::array<std::vector<double>, 3>;

struct PreparedCloud {
    Cloud points;
    Vec3 mean{};
    std::vector<double> profiles;
    Axes axes;
    std::optional<Mat3> pca_axes;
};

struct AssignmentGridUpdate {
    bool valid = false;
    bool rebuilt = false;
};

struct PairGrid {
    Cloud& transformed;
    CostBuffer& costs;
    std::vector<AssignmentRowMinimum>& raw_row_minima;
    std::vector<AssignmentRowMinimum>& reduced_row_minima;
    std::optional<RigidTransform> cached_transform;
    std::optional<Loss> cached_loss;
    bool raw_row_minima_valid = false;
    std::size_t row_count = 0;
    std::size_t column_count = 0;

    PairGrid(MatchWorkspace& workspace, std::size_t count);
    PairGrid(
        MatchWorkspace& workspace, std::size_t row_count,
        std::size_t column_count);
    void remember(const RigidTransform& pose, Loss loss);
    bool update(const Cloud& source, const Axes& target, const RigidTransform& pose, Loss loss);
    AssignmentGridUpdate update_assignment(
        const Cloud& source, const Axes& target,
        const RigidTransform& pose, Loss loss,
        std::span<const double> column_potentials,
        bool reduced_minima);
};

PreparedCloud prepare_cloud(
    const double* coordinates, std::size_t count,
    const Initialization& initialization);
PreparedCloud center(
    const double* data, std::size_t count,
    bool build_axes = false);
void prepare_axes(PreparedCloud& cloud);
void prepare_pca_axes(PreparedCloud& cloud);
void restore_translation(RigidTransform& pose, const Vec3& source_mean, const Vec3& target_mean);
std::vector<double> profiles(const PreparedCloud& cloud, std::size_t quantiles);
FitMoments fixed_assignment_moments(
    const Cloud& source, const Cloud& target,
    const std::vector<std::size_t>& assignment, const RigidTransform& pose, Loss loss);
RigidTransform initial_transform(
    const PreparedCloud& source, const PreparedCloud& target,
    const Initialization& initialization, MatchWorkspace& workspace,
    std::int64_t* profile_cost_ns = nullptr,
    std::int64_t* profile_solve_ns = nullptr,
    std::int64_t* profile_fit_ns = nullptr,
    std::size_t matched_count = 0);

bool evaluate_costs(
    const Vec3& moved, const Axes& target, Loss loss, double* costs);
bool evaluate_assignment_costs(
    const Vec3& moved, const Axes& target, Loss loss, double* costs,
    AssignmentRowMinimum& raw_minimum,
    const double* column_potentials = nullptr,
    AssignmentRowMinimum* reduced_minimum = nullptr);
bool evaluate_costs_with_log_plan(
    const Vec3& moved, const Axes& target, Loss loss, double* costs,
    double& objective, const double* plan);
bool evaluate_costs_with_scaled_plan(
    const Vec3& moved, const Axes& target, Loss loss, double* costs,
    double& objective, const ScaledPlanRow& plan);
void add_fit_row_from_log_plan(
    FitMoments& moments, const Vec3& source, const Vec3& moved,
    const Axes& target, Loss loss, const double* plan);
void add_fit_row_from_scaled_plan(
    FitMoments& moments, const Vec3& source, const Vec3& moved,
    const Axes& target, Loss loss, const ScaledPlanRow& plan,
    const double* costs, double& entropy);
bool evaluate_search_assignment_row(
    const Vec3& source, const Vec3& moved, const Axes& target,
    const Axes& inverse_target, std::size_t row, double* costs,
    std::size_t* nearest, double* first, double* second,
    const double* columns, AssignmentRowMinimum& minimum,
    bool seeded, bool cached);

}  // namespace pocketregister_native::detail
