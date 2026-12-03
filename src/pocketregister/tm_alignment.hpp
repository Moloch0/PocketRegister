#pragma once

#include "types.hpp"

namespace pocketregister_native::detail {

struct PreparedCloud;

AlignmentRun align_tm_prepared(
    const PreparedCloud& source, const PreparedCloud& target,
    std::size_t matched_count,
    const Objective& objective, const AlignmentOptions& options);

AlignmentRun align_tm(
    const float* source, std::size_t source_count,
    const float* target, std::size_t target_count,
    std::size_t matched_count,
    const Objective& objective, const AlignmentOptions& options);

}  // namespace pocketregister_native::detail
