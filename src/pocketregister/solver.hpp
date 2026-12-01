#pragma once

#include "types.hpp"

#include <cstddef>

namespace pocketregister_native {

Alignment align_transport(
    const double* source, const double* target, std::size_t count,
    const Objective& objective, const Initialization& initialization,
    const TransportOptions& options);
AlignmentSearch search_alignments(
    const double* source, std::size_t source_count,
    const double* target, std::size_t target_count,
    std::size_t matched_count,
    const Objective& objective, const Initialization& initialization,
    const SearchOptions& options);
RMSDSearchResult search_rmsd(
    const double* source, std::size_t source_count,
    const double* target, std::size_t target_count,
    std::size_t matched_count,
    std::uint32_t relaxation_mask, std::size_t beam_size,
    bool profile_seed = false, std::size_t pca_seed_count = 4,
    std::size_t cross_seed_beam_size = 4);
LandscapeCertificate certify_landscape(
    const double* source, const double* target, std::size_t count,
    const Objective& objective, const LandscapeOptions& options);

}  // namespace pocketregister_native
