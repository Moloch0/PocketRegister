#pragma once

#include "types.hpp"

#include <cstddef>

namespace pocketregister_native::detail {

struct PreparedCloud;

RMSDAlignmentRun align_rmsd(
    const float* source, std::size_t source_count,
    const float* target, std::size_t target_count,
    std::size_t matched_count,
    std::uint32_t relaxation_mask, std::size_t beam_size,
    bool profile_seed, std::size_t pca_seed_count,
    std::size_t cross_seed_beam_size);

RMSDAlignmentRun align_rmsd_prepared(
    const PreparedCloud& source, const PreparedCloud& target,
    std::size_t matched_count,
    std::uint32_t relaxation_mask, std::size_t beam_size,
    bool profile_seed, std::size_t pca_seed_count,
    std::size_t cross_seed_beam_size);

}  // namespace pocketregister_native::detail
