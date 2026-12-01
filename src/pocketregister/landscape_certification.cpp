#include "alignment.hpp"
#include "landscape_certification.hpp"
#include "transform_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <numbers>
#include <queue>
#include <stdexcept>

namespace pocketregister_native::detail {

// Quaternion coordinates followed by translation coordinates in units of the
// translation box radius. Each chart fixes one quaternion coordinate to +1.
using RegionCoordinates = std::array<double, 7>;
using LogInterval = std::array<long double, 2>;

struct TransformRegion {
    std::size_t chart;
    RegionCoordinates lo{-1, -1, -1, -1, -1, -1, -1};
    RegionCoordinates hi{1, 1, 1, 1, 1, 1, 1};
    RigidTransform transform;
    double diameter = 0;
    double variation = 0;
    std::size_t split_axis = 0;
    LogInterval log_volume;
    LogInterval log_mass;
    Interval energy{0, infinity};
    Interval center{};
    std::vector<std::size_t> assignment;
    std::vector<double> columns;
    double feasible_loss = infinity;
    bool solved = false;
};

double cloud_rms_radius(const Cloud& points) {
    long double squared = 0;
    for (const auto& p : points) {
        for (double coordinate : p) {
            squared += static_cast<long double>(coordinate) * coordinate;
        }
    }
    return static_cast<double>(std::sqrt(squared / points.size()));
}

void set_geometry(TransformRegion& cell, double translation_radius, double source_rms,
                  double target_rms, double scale) {
    const std::size_t dimensions = translation_radius > 0 ? cell.lo.size() : 4;
    RegionCoordinates middle{};
    long double log_box = 0;
    long double min_q_squared = 0, max_q_squared = 0;
    double rotation_radius_squared = 0, translation_radius_squared = 0, longest = 0;
    for (std::size_t axis = 0; axis < dimensions; ++axis) {
        const double lo = cell.lo[axis], hi = cell.hi[axis];
        middle[axis] = std::midpoint(lo, hi);
        if (axis < 4) {
            const long double min_abs = std::clamp(0.0, lo, hi);
            const long double max_abs = std::max(std::abs(lo), std::abs(hi));
            min_q_squared += min_abs * min_abs;
            max_q_squared += max_abs * max_abs;
        }
        if (axis == cell.chart) {
            continue;
        }
        const double width = hi - lo;
        if (width > longest && middle[axis] > lo && middle[axis] < hi) {
            longest = width;
            cell.split_axis = axis;
        }
        const double half = std::max(middle[axis] - lo, hi - middle[axis]);
        if (axis < 4) {
            rotation_radius_squared += half * half;
        } else {
            translation_radius_squared += half * half;
        }
        log_box += std::log(static_cast<long double>(width) / (axis < 4 ? 1 : 2));
    }
    cell.diameter = 2 * std::sqrt(rotation_radius_squared + translation_radius_squared);
    const long double log_pi = std::log(std::numbers::pi_v<long double>);
    cell.log_volume = {
        log_box - 2 * (log_pi + std::log(max_q_squared)),
        log_box - 2 * (log_pi + std::log(min_q_squared))};

    const auto [w, x, y, z, tx, ty, tz] = middle;
    cell.transform.rotation = rotation_from_chart({w, x, y, z});
    cell.transform.translation = {
        translation_radius * tx, translation_radius * ty, translation_radius * tz};
    const double rotation_displacement = std::min(2.0, 2 * std::sqrt(rotation_radius_squared));
    if (scale == infinity) {
        // Squared loss changes only in the cross term, with fixed marginals.
        cell.variation = 2 * rotation_displacement * source_rms * target_rms;
    } else {
        // max of d/dr L_d(r^2) is 9*d/(8*sqrt(3)). Average point
        // displacement is at most its RMS under the fixed source marginal.
        const double shift = translation_radius * std::sqrt(translation_radius_squared);
        cell.variation = std::min(scale * scale, (9 / (8 * std::sqrt(3.0))) * scale *
                                  (rotation_displacement * source_rms + shift));
    }
}

long double log_sum(long double a, long double b) {
    const auto high = std::max(a, b);
    if (high == -infinity) {
        return high;
    }
    return high + std::log1p(std::exp(std::min(a, b) - high));
}

long double log_width(LogInterval mass) {
    return mass[1] + std::log(-std::expm1(mass[0] - mass[1]));
}

bool regions_touch(const TransformRegion& a, const TransformRegion& b) {
    const auto overlap = [&](double sign) {
        for (std::size_t k = 0; k < a.lo.size(); ++k) {
            const double factor = k < 4 ? sign : 1;
            const double lo = factor * (factor > 0 ? b.lo[k] : b.hi[k]);
            const double hi = factor * (factor > 0 ? b.hi[k] : b.lo[k]);
            if (a.hi[k] < lo || hi < a.lo[k]) {
                return false;
            }
        }
        return true;
    };
    // At a chart seam the two ratio vectors agree up to a sign.
    return overlap(1) || (a.chart != b.chart && overlap(-1));
}

std::size_t component_root(std::vector<std::size_t>& parents, std::size_t leaf) {
    while (leaf != parents[leaf]) {
        parents[leaf] = parents[parents[leaf]];
        leaf = parents[leaf];
    }
    return leaf;
}

void validate_landscape_options(const LandscapeOptions& config) {
    if (!positive_finite(config.temperature) || !positive_finite(config.split_gap_scale) ||
        !positive_finite(config.minimum_mass) || config.minimum_mass > 1 ||
        config.max_center_solves < 0 || config.max_splits < 0 ||
        config.max_mode_refinements < 0 || config.refinement_iterations < 0 ||
        config.fair_interval < 1 || config.refinement_tolerance < 0 ||
        !std::isfinite(config.refinement_tolerance)) {
        throw std::invalid_argument("invalid alignment region temperature, mass threshold or budget");
    }
    for (const auto value : {config.optimum_tolerance, config.free_energy_tolerance,
                             config.sublevel_energy}) {
        if (value && (!std::isfinite(*value) || *value < 0)) {
            throw std::invalid_argument("alignment region energies must be finite and nonnegative");
        }
    }
}

class LandscapeSearch {
public:
    LandscapeSearch(const PreparedCloud& x, const PreparedCloud& y,
                 const Objective& objective,
                 const LandscapeOptions& options)
        : x(x), y(y), objective(objective), options(options), count(x.points.size()),
          scale(objective.d0.value_or(infinity)),
          loss(objective.kind == ObjectiveKind::rmsd
                   ? Loss::rmsd()
                   : Loss::tm(*objective.d0)),
          grid(workspace, count),
          translation_radius(loss.is_rmsd() ? 0 : cloud_radius(x.points) + cloud_radius(y.points)),
          source_rms(cloud_rms_radius(x.points)), target_rms(cloud_rms_radius(y.points)) {}

    LandscapeCertificate run();

private:
    void initialize(TransformRegion& cell);
    void evaluate(TransformRegion& cell);
    void solve_center(TransformRegion& cell);
    void update_bounds(TransformRegion& cell) const;
    void refine(const FeasibleAlignment& start, Alignment* mode = nullptr);
    bool can_solve(const TransformRegion& cell) const;
    bool can_split(const TransformRegion& cell) const;
    void split(std::size_t index);
    void summarize();
    void decode_modes();

    const PreparedCloud& x;
    const PreparedCloud& y;
    const Objective& objective;
    const LandscapeOptions& options;
    const std::size_t count;
    const double scale;
    const Loss loss;
    MatchWorkspace workspace;
    PairGrid grid;
    const double translation_radius, source_rms, target_rms;
    std::vector<TransformRegion> leaves;
    FeasibleAlignment best{RigidTransform{}, {}, infinity};
    FeasibleAlignment best_center{RigidTransform{}, {}, infinity};
    int best_iterations = 0;
    LandscapeCertificate result;
};

void LandscapeSearch::update_bounds(TransformRegion& cell) const {
    const double lower = std::max(cell.energy[0], cell.center[0] - cell.variation);
    const double upper = std::min(cell.energy[1], cell.center[1] + cell.variation);
    if (lower <= upper) {
        cell.energy = {lower, upper};
    }
}

void LandscapeSearch::evaluate(TransformRegion& cell) {
    long double primal = 0, dual = 0;
    double cost_scale = 0;
    for (std::size_t row = 0; row < count; ++row) {
        const double* costs = grid.costs.data() + row * count;
        double minimum = infinity;
        double largest = 0;
#pragma omp simd reduction(min:minimum) reduction(max:largest)
        for (std::size_t col = 0; col < count; ++col) {
            minimum = std::min(minimum, costs[col] - cell.columns[col]);
            largest = std::max(largest, costs[col]);
        }
        const std::size_t col = cell.assignment[row];
        primal += costs[col];
        dual += static_cast<long double>(minimum) + cell.columns[col];
        cost_scale = std::max({cost_scale, largest, std::abs(cell.columns[row])});
    }
    cell.feasible_loss = static_cast<double>(primal / count);
    // Allow for floating-point roundoff when intersecting inherited bounds.
    const auto unit_error = 64 * std::numeric_limits<double>::epsilon();
    const auto error = std::max(unit_error * cost_scale, (unit_error * count) * cell.feasible_loss);
    const double lower = std::max(cell.energy[0], static_cast<double>(dual / count) - error);
    const double upper = std::min(cell.energy[1], cell.feasible_loss + error);
    // Keep the inherited enclosure if finite-precision bounds disagree.
    cell.center = lower <= upper ? Interval{lower, upper} : cell.energy;
    update_bounds(cell);
    if (cell.feasible_loss < best_center.loss) {
        best_center = {cell.transform, cell.assignment, cell.feasible_loss};
    }
    if (cell.feasible_loss < best.loss) {
        best = {cell.transform, cell.assignment, cell.feasible_loss};
        best_iterations = 0;
    }
}

void LandscapeSearch::initialize(TransformRegion& cell) {
    set_geometry(cell, translation_radius, source_rms, target_rms, scale);
    if (!grid.update(x.points, y.axes, cell.transform, loss)) {
        throw std::overflow_error("alignment region cost is out of range");
    }
    ++result.cheap_centers;
    evaluate(cell);
}

void LandscapeSearch::solve_center(TransformRegion& cell) {
    if (!grid.update(x.points, y.axes, cell.transform, loss)) {
        throw std::overflow_error("alignment region cost is out of range");
    }
    cell.assignment = workspace.assignment.solve_seeded(grid.costs, cell.assignment, cell.columns);
    const auto columns = workspace.assignment.column_potentials();
    cell.columns.assign(columns.begin(), columns.end());
    cell.solved = true;
    evaluate(cell);
}

void LandscapeSearch::refine(const FeasibleAlignment& start, Alignment* mode) {
    FeasibleAlignment alignment = start;
    int iterations = close_alignment(
        x, y, options.refinement_iterations, options.refinement_tolerance,
        loss, grid, workspace.assignment, alignment);
    if (!loss.is_rmsd() &&
        std::any_of(
            alignment.transform.translation.begin(), alignment.transform.translation.end(),
                    [&](double value) { return std::abs(value) > translation_radius; })) {
        alignment = start;
        iterations = 0;
    }
    if (alignment.loss < best.loss) {
        best = alignment;
        best_iterations = iterations;
    }
    if (mode) {
        mode->closure_iterations = iterations;
        finish_alignment(*mode, std::move(alignment), x, y, loss);
    }
}

bool LandscapeSearch::can_solve(const TransformRegion& cell) const {
    return !cell.solved && cell.center[1] > cell.center[0] &&
           result.center_solves < options.max_center_solves;
}

bool LandscapeSearch::can_split(const TransformRegion& cell) const {
    const auto axis = cell.split_axis;
    const double middle = std::midpoint(cell.lo[axis], cell.hi[axis]);
    return result.splits < options.max_splits && middle > cell.lo[axis] && middle < cell.hi[axis] &&
           (cell.center[1] - cell.center[0] <= options.split_gap_scale * cell.diameter ||
            can_solve(cell));
}

void LandscapeSearch::split(std::size_t index) {
    auto& parent = leaves[index];
    const double tolerance = options.split_gap_scale * parent.diameter;
    if (parent.center[1] - parent.center[0] > tolerance) {
        solve_center(parent);
        ++result.center_solves;
        if (parent.center[1] - parent.center[0] > tolerance) {
            return;
        }
    }
    auto left = parent, right = parent;
    const auto axis = parent.split_axis;
    left.hi[axis] = right.lo[axis] = std::midpoint(parent.lo[axis], parent.hi[axis]);
    left.solved = right.solved = false;
    initialize(left);
    initialize(right);
    parent = std::move(left);
    leaves.push_back(std::move(right));
    ++result.splits;
}

void LandscapeSearch::summarize() {
    double reference = infinity;
    double largest_upper = 0;
    for (const auto& cell : leaves) {
        reference = std::min(reference, cell.energy[0]);
        largest_upper = std::max(largest_upper, cell.energy[1]);
    }
    const long double temperature = options.temperature;
    LogInterval log_z{-infinity, -infinity};
    for (auto& cell : leaves) {
        cell.log_mass = {
            cell.log_volume[0] - (static_cast<long double>(cell.energy[1]) - reference) / temperature,
            cell.log_volume[1] - (static_cast<long double>(cell.energy[0]) - reference) / temperature};
        log_z[0] = log_sum(log_z[0], cell.log_mass[0]);
        log_z[1] = log_sum(log_z[1], cell.log_mass[1]);
    }
    // The reference measure is normalized, even though individual box
    // volumes are only enclosed. Use this to tighten the integral bounds.
    log_z[0] = std::min(0.L, std::max(log_z[0],
        -(static_cast<long double>(largest_upper) - reference) / temperature));
    log_z[1] = std::max(log_z[0], std::min(0.L, log_z[1]));
    const auto error = (64 * std::numeric_limits<double>::epsilon() * count) * best.loss;
    const double upper = best.loss + error;
    result.energy = {std::min(reference, upper), upper};
    result.free_energy = {
        static_cast<double>(reference - temperature * log_z[1]),
        static_cast<double>(reference - temperature * log_z[0])};
    if (options.optimum_tolerance) {
        result.optimum_tolerance_met =
            result.energy[1] - result.energy[0] <= *options.optimum_tolerance;
    }
    if (options.free_energy_tolerance) {
        result.free_energy_met = temperature * (log_z[1] - log_z[0]) <=
                                 *options.free_energy_tolerance;
    }
}

void LandscapeSearch::decode_modes() {
    if (!options.sublevel_energy) {
        return;
    }
    const auto size = leaves.size();
    const double level = *options.sublevel_energy;
    std::vector<std::size_t> outer(size), inner(size);
    std::iota(outer.begin(), outer.end(), 0);
    std::iota(inner.begin(), inner.end(), 0);
    for (std::size_t i = 0; i < size; ++i) {
        if (leaves[i].energy[0] > level) {
            continue;
        }
        result.ambiguous_leaves += leaves[i].energy[1] > level;
        for (std::size_t j = 0; j < i; ++j) {
            if (leaves[j].energy[0] > level || !regions_touch(leaves[i], leaves[j])) {
                continue;
            }
            outer[component_root(outer, j)] = component_root(outer, i);
            if (leaves[i].energy[1] <= level && leaves[j].energy[1] <= level) {
                inner[component_root(inner, j)] = component_root(inner, i);
            }
        }
    }
    struct Core {
        long double log_lower = -infinity;
        std::optional<std::size_t> representative;
    };
    std::vector<Core> cores(size);
    for (std::size_t i = 0; i < size; ++i) {
        if (leaves[i].energy[1] <= level) {
            auto& core = cores[component_root(inner, i)];
            core.log_lower = log_sum(core.log_lower, leaves[i].log_mass[0]);
            if (!core.representative ||
                leaves[i].center[1] < leaves[*core.representative].center[1]) {
                core.representative = i;
            }
        }
    }
    std::vector<std::optional<std::size_t>> best_core(size);
    for (std::size_t i = 0; i < size; ++i) {
        if (cores[i].representative) {
            auto& selected = best_core[component_root(outer, i)];
            if (!selected || cores[i].log_lower > cores[*selected].log_lower) {
                selected = i;
            }
        }
    }
    struct Decode {
        double mass_lower;
        std::size_t mode;
        std::size_t center;
    };
    std::vector<Decode> decode;
    for (std::size_t i = 0; i < size; ++i) {
        if (leaves[i].energy[0] > level || outer[i] != i) {
            continue;
        }
        long double outer_upper = -infinity, outside_outer_lower = -infinity;
        long double outside_core_upper = -infinity;
        for (std::size_t j = 0; j < size; ++j) {
            if (component_root(outer, j) == i) {
                outer_upper = log_sum(outer_upper, leaves[j].log_mass[1]);
            } else {
                outside_outer_lower = log_sum(outside_outer_lower, leaves[j].log_mass[0]);
            }
            if (!best_core[i] || component_root(inner, j) != *best_core[i]) {
                outside_core_upper = log_sum(outside_core_upper, leaves[j].log_mass[1]);
            }
        }
        const long double lo = best_core[i] ? cores[*best_core[i]].log_lower : -infinity;
        const double lower = static_cast<double>(std::exp(-log_sum(0, outside_core_upper - lo)));
        const double upper = static_cast<double>(std::exp(-log_sum(0, outside_outer_lower - outer_upper)));
        if (lower >= options.minimum_mass && best_core[i]) {
            decode.push_back({lower, result.modes.size(), *cores[*best_core[i]].representative});
        }
        result.modes.push_back({{lower, upper}, std::nullopt});
    }
    std::stable_sort(decode.begin(), decode.end(),
                     [](const auto& a, const auto& b) { return a.mass_lower > b.mass_lower; });
    const std::size_t budget = std::min(decode.size(), static_cast<std::size_t>(options.max_mode_refinements));
    for (std::size_t i = 0; i < budget; ++i) {
        const auto& candidate = decode[i];
        auto& cell = leaves[candidate.center];
        if (!cell.solved) {
            solve_center(cell);
        }
        auto& alignment = result.modes[candidate.mode].alignment.emplace();
        refine({cell.transform, cell.assignment, cell.feasible_loss}, &alignment);
    }
}

LandscapeCertificate LandscapeSearch::run() {
    if (!std::isfinite(translation_radius) || !std::isfinite(source_rms + target_rms)) {
        throw std::overflow_error("alignment region domain is out of range");
    }
    const double limit = loss.is_rmsd() ? infinity : scale * scale;
    for (std::size_t chart = 0; chart < 4; ++chart) {
        TransformRegion cell{};
        cell.chart = chart;
        cell.lo[chart] = cell.hi[chart] = 1;
        cell.energy[1] = limit;
        cell.assignment.resize(count);
        std::iota(cell.assignment.begin(), cell.assignment.end(), 0);
        cell.columns.assign(count, 0);
        if (!leaves.empty()) {
            cell.assignment = leaves.front().assignment;
            cell.columns = leaves.front().columns;
        }
        initialize(cell);
        if (chart == 0 && can_solve(cell)) {
            solve_center(cell);
            ++result.center_solves;
        }
        if (chart == 0) {
            refine({cell.transform, cell.assignment, cell.feasible_loss});
        }
        leaves.push_back(std::move(cell));
    }

    int adaptive_count = 0;
    bool prefer_optimum = true;
    summarize();
    while (!result.optimum_tolerance_met.value_or(true) ||
           !result.free_energy_met.value_or(true)) {
        std::optional<std::size_t> optimum_leaf, mass_leaf;
        std::size_t largest = 0;
        for (std::size_t i = 0; i < leaves.size(); ++i) {
            const auto& cell = leaves[i];
            if (cell.diameter > leaves[largest].diameter) {
                largest = i;
            }
            if (!can_solve(cell) && !can_split(cell)) {
                continue;
            }
            if (!result.optimum_tolerance_met.value_or(true) &&
                result.energy[1] - cell.energy[0] > *options.optimum_tolerance &&
                (!optimum_leaf || cell.energy[0] < leaves[*optimum_leaf].energy[0])) {
                optimum_leaf = i;
            }
            if (!result.free_energy_met.value_or(true) &&
                (!mass_leaf || log_width(cell.log_mass) > log_width(leaves[*mass_leaf].log_mass))) {
                mass_leaf = i;
            }
        }
        if (adaptive_count == options.fair_interval || (!optimum_leaf && !mass_leaf)) {
            if (!can_split(leaves[largest])) {
                break;
            }
            const int previous = result.splits;
            split(largest);
            result.fair_splits += result.splits > previous;
            adaptive_count = 0;
        } else {
            const std::size_t index = optimum_leaf && (prefer_optimum || !mass_leaf)
                ? *optimum_leaf : *mass_leaf;
            prefer_optimum = !prefer_optimum;
            auto& cell = leaves[index];
            if (can_solve(cell) &&
                (!can_split(cell) || cell.center[1] - cell.center[0] > 2 * cell.variation)) {
                solve_center(cell);
                ++result.center_solves;
            } else {
                split(index);
            }
            ++adaptive_count;
        }
        summarize();
    }
    const RigidTransform initial;
    if (best_center.transform.rotation != initial.rotation ||
        best_center.transform.translation != initial.translation) {
        refine(best_center);
    }
    decode_modes();
    summarize();
    if (loss.is_rmsd()) {
        result.score = {std::sqrt(result.energy[0]), std::sqrt(result.energy[1])};
    } else {
        result.score = {std::clamp(1 - result.energy[1] / limit, 0.0, 1.0),
                        std::clamp(1 - result.energy[0] / limit, 0.0, 1.0)};
    }
    result.best.closure_iterations = best_iterations;
    finish_alignment(result.best, std::move(best), x, y, loss);
    return std::move(result);
}

LandscapeCertificate certify_landscape(
    const double* source, const double* target, std::size_t count,
    const Objective& objective, const LandscapeOptions& options) {
    validate_objective(objective);
    validate_landscape_options(options);
    if (count == 0) {
        throw std::invalid_argument("alignment requires at least one point in each cloud");
    }
    if (count > std::vector<double>().max_size() / count) {
        throw std::length_error("alignment point count is too large for dense matching");
    }
    auto x = center(source, count);
    auto y = center(target, count);
    if (cloud_radius(x.points) == 0 && cloud_radius(y.points) == 0) {
        LandscapeCertificate result{};
        FeasibleAlignment alignment{RigidTransform{}, std::vector<std::size_t>(count), 0};
        std::iota(alignment.assignment.begin(), alignment.assignment.end(), 0);
        finish_alignment(result.best, std::move(alignment), x, y,
                         objective.kind == ObjectiveKind::rmsd
                             ? Loss::rmsd()
                             : Loss::tm(*objective.d0));
        const double score = objective.kind == ObjectiveKind::tm ? 1 : 0;
        result.score = {score, score};
        if (options.optimum_tolerance) {
            result.optimum_tolerance_met = true;
        }
        if (options.free_energy_tolerance) {
            result.free_energy_met = true;
        }
        if (options.sublevel_energy) {
            AlignmentMode mode{{1, 1}, std::nullopt};
            if (options.max_mode_refinements > 0) {
                mode.alignment = result.best;
            }
            result.modes.push_back(std::move(mode));
        }
        return result;
    }
    prepare_axes(y);
    return LandscapeSearch(x, y, objective, options).run();
}

}  // namespace pocketregister_native::detail

