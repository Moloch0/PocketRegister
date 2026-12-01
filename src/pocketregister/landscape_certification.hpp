#pragma once

#include "solver.hpp"

namespace pocketregister_native::detail {

LandscapeCertificate certify_landscape(
    const double* source, const double* target, std::size_t count,
    const Objective& objective, const LandscapeOptions& options);

}  // namespace pocketregister_native::detail
