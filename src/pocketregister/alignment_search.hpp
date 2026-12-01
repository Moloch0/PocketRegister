#pragma once

#include "rmsd_search.hpp"
#include "solver.hpp"

namespace pocketregister_native::detail {

AlignmentSearch search_tm_alignments(
    const double* source, std::size_t source_count,
    const double* target, std::size_t target_count,
    std::size_t matched_count,
    const Objective& objective, const SearchOptions& options);
AlignmentSearch search_alignments(
    const double* source, std::size_t source_count,
    const double* target, std::size_t target_count,
    std::size_t matched_count,
    const Objective& objective, const Initialization& initialization,
    const SearchOptions& options);

}  // namespace pocketregister_native::detail
