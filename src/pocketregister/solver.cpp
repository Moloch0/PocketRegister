#include "alignment.hpp"
#include "alignment_search.hpp"
#include "landscape_certification.hpp"

namespace pocketregister_native {

Alignment align_transport(
    const double* source, const double* target, std::size_t count,
    const Objective& objective, const Initialization& initialization,
    const TransportOptions& options) {
    return detail::align_transport(
        source, target, count, objective, initialization, options);
}

AlignmentSearch search_alignments(
    const double* source, std::size_t source_count,
    const double* target, std::size_t target_count,
    std::size_t matched_count,
    const Objective& objective, const Initialization& initialization,
    const SearchOptions& options) {
    return detail::search_alignments(
        source, source_count, target, target_count, matched_count,
        objective, initialization, options);
}

RMSDSearchResult search_rmsd(
    const double* source, std::size_t source_count,
    const double* target, std::size_t target_count,
    std::size_t matched_count,
    std::uint32_t relaxation_mask, std::size_t beam_size,
    bool profile_seed, std::size_t pca_seed_count,
    std::size_t cross_seed_beam_size) {
    return detail::search_rmsd(
        source, source_count, target, target_count, matched_count,
        relaxation_mask, beam_size, profile_seed, pca_seed_count,
        cross_seed_beam_size);
}

LandscapeCertificate certify_landscape(
    const double* source, const double* target, std::size_t count,
    const Objective& objective, const LandscapeOptions& options) {
    return detail::certify_landscape(source, target, count, objective, options);
}

}  // namespace pocketregister_native
