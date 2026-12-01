#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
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
enum class InitializationMethod { profile, gw };
enum class TMTransportSchedule { full, skip_final, rmsd_only };
enum class StopReason { converged, budget, numerical_failure };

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

struct Initialization {
    InitializationMethod method = InitializationMethod::profile;
    int profile_quantiles = 8;
    int gw_iterations = 5;
};

struct TransportRefinement {
    double epsilon = 1.0;
    int transform_iterations = 8;
    int sinkhorn_iterations = 30;
    double marginal_tolerance = 1e-6;
    double transform_tolerance = 1e-5;
};

struct TransportOptions {
    TransportRefinement refinement;
    bool anneal_scale = true;
    int closure_iterations = 8;
    double loss_tolerance = 1e-8;
    TMTransportSchedule tm_schedule = TMTransportSchedule::full;
};

struct SearchOptions {
    int tm_mm_iterations = 8;
    double mm_tolerance = 1e-8;
};

struct TransportStage {
    double scale;
    int iterations = 0;
    std::size_t sinkhorn_iterations = 0;
    std::optional<double> marginal_error;
    std::optional<double> loss;
    StopReason stop = StopReason::budget;
};

struct Alignment {
    RigidTransform transform;
    std::vector<std::size_t> assignment;
    double rmsd = 0;
    std::optional<double> tm_score;
    double loss = 0;
    std::vector<TransportStage> transport_stages;
    int closure_iterations = 0;
};

struct AssignmentQuery {
    std::uint64_t transform_key;
    std::string_view source;
    std::optional<double> priority;
    std::size_t assignment_id;
    bool new_assignment;
    double rmsd;
    double best_rmsd;
    double query_loss;
    double fitted_loss;
    std::optional<double> query_tm_score;
    std::optional<double> fitted_tm_score;
    std::optional<double> best_tm_score;
    std::int64_t elapsed_ns;
};

struct AlignmentSearch {
    Alignment best;
    std::size_t initialization_assignment_calls = 0;
    std::size_t unique_assignments = 0;
    std::size_t global_query_count = 0;
    std::size_t heap_query_count = 0;
    std::size_t profile_query_count = 0;
    std::int64_t initialization_ns = 0;
    std::int64_t profile_feature_ns = 0;
    std::int64_t profile_cost_ns = 0;
    std::int64_t profile_solve_ns = 0;
    std::int64_t profile_fit_ns = 0;
    std::int64_t assignment_ns = 0;
    std::int64_t assignment_cost_ns = 0;
    std::int64_t assignment_solve_ns = 0;
    std::int64_t assignment_score_ns = 0;
    std::int64_t proposal_ns = 0;
    std::int64_t proposal_priority_ns = 0;
    std::int64_t proposal_relaxation_ns = 0;
    std::size_t annealed_candidate_count = 0;
    std::size_t annealed_duplicate_count = 0;
    std::int64_t annealing_ns = 0;
    std::int64_t total_ns = 0;
    std::string_view stop = "budget";
    std::vector<AssignmentQuery> queries;
};

struct RMSDClosureStep {
    std::size_t basin = 0;
    std::size_t iteration = 0;
    std::uint64_t rotation_key = 0;
    std::size_t assignment_id = 0;
    bool rotation_cache_hit = false;
    bool assignment_cache_hit = false;
    bool repeated_assignment = false;
    double query_loss = 0;
    double fitted_loss = 0;
    double query_rmsd = 0;
    double fitted_rmsd = 0;
};

struct RMSDBasin {
    std::size_t index = 0;
    std::size_t queries = 0;
    std::size_t unique_assignments = 0;
    std::size_t repeated_assignment_id = 0;
    double best_loss = 0;
    double best_rmsd = 0;
};

struct RMSDRelaxationCandidate {
    std::size_t pca = 0;
    std::size_t round = 0;
    std::size_t parent_assignment_id = 0;
    std::string_view source;
    std::string_view resolution;
    std::uint64_t rotation_key = 0;
    std::size_t assignment_id = 0;
    double query_loss = 0;
    double fitted_loss = 0;
    bool accepted = false;
};

struct RMSDSearchResult {
    Alignment best;
    std::size_t best_pca = 0;
    std::size_t best_stage = 0;
    std::string_view best_source = "hard";
    std::size_t pca_candidates = 0;
    std::size_t cross_seed_beam_size = 4;
    std::size_t cross_seed_screening_queries = 0;
    std::array<double, 4> pca_screening_fitted_rmsd{};
    bool profile_seed = false;
    std::int64_t profile_feature_ns = 0;
    std::int64_t profile_cost_ns = 0;
    std::int64_t profile_solve_ns = 0;
    std::int64_t profile_fit_ns = 0;
    std::size_t relaxation_beam_size = 1;
    std::size_t relaxation_rounds = 0;
    std::size_t relaxation_expanded_states = 0;
    std::size_t relaxation_candidates = 0;
    std::size_t relaxation_dual_certificates = 0;
    std::size_t relaxation_row_bijections = 0;
    std::size_t relaxation_column_bijections = 0;
    std::size_t relaxation_lsap_solves = 0;
    std::size_t relaxation_accepted = 0;
    std::size_t unique_rotations = 0;
    std::size_t unique_assignments = 0;
    std::int64_t total_ns = 0;
    std::vector<RMSDBasin> basins;
    std::vector<RMSDClosureStep> steps;
    std::vector<RMSDRelaxationCandidate> relaxation_trace;
};

using Interval = std::array<double, 2>;

struct LandscapeOptions {
    double temperature = 1;
    std::optional<double> optimum_tolerance = 0.05;
    std::optional<double> free_energy_tolerance = 0.05;
    int max_center_solves = 196;
    int max_splits = 96;
    int fair_interval = 8;
    double split_gap_scale = 1;
    std::optional<double> sublevel_energy;
    double minimum_mass = 0.04;
    int max_mode_refinements = 8;
    int refinement_iterations = 8;
    double refinement_tolerance = 1e-8;
};

struct AlignmentMode {
    Interval mass;
    std::optional<Alignment> alignment;
};

struct LandscapeCertificate {
    Alignment best;
    Interval energy;
    Interval score;
    Interval free_energy;
    std::optional<bool> optimum_tolerance_met;
    std::optional<bool> free_energy_met;
    int center_solves = 0;
    int splits = 0;
    int fair_splits = 0;
    std::size_t cheap_centers = 0;
    std::size_t ambiguous_leaves = 0;
    std::vector<AlignmentMode> modes;
};

}  // namespace pocketregister_native
