#pragma once

#include "types.hpp"

#include <cstddef>

namespace pocketregister_native::detail {

struct PreparedCloud;

RMSDSearchResult search_rmsd(
    const double* source, std::size_t source_count,
    const double* target, std::size_t target_count,
    std::size_t matched_count,
    std::uint32_t relaxation_mask, std::size_t beam_size,
    bool profile_seed = false, std::size_t pca_seed_count = 4,
    std::size_t cross_seed_beam_size = 1);

RMSDSearchResult search_rmsd_prepared(
    PreparedCloud& source, PreparedCloud& target,
    std::size_t matched_count,
    std::uint32_t relaxation_mask, std::size_t beam_size,
    bool profile_seed = false, std::size_t pca_seed_count = 4,
    std::size_t cross_seed_beam_size = 1);

}  // namespace pocketregister_native::detail
