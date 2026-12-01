#include "objective.hpp"

#include <cmath>
#include <stdexcept>

namespace pocketregister_native::detail {

bool positive_finite(double value) { return value > 0 && std::isfinite(value); }

void validate_objective(const Objective& config) {
    if (config.kind == ObjectiveKind::tm) {
        if (!config.d0 || !positive_finite(*config.d0) ||
            !positive_finite(*config.d0 * *config.d0)) {
            throw std::invalid_argument(
                "TM alignment requires a positive d0 with a finite positive square");
        }
    } else if (config.d0) {
        throw std::invalid_argument("d0 is only used with objective='tm'");
    }
}

}  // namespace pocketregister_native::detail
