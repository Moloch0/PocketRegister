#pragma once

#include "assignment.hpp"
#include "cost_buffer.hpp"
#include "rigid_fit.hpp"
#include "transport.hpp"

namespace pocketregister_native {

struct MatchWorkspace {
    std::vector<Vec3> transformed;
    CostBuffer costs;
    std::vector<AssignmentRowMinimum> raw_row_minima;
    std::vector<AssignmentRowMinimum> reduced_row_minima;
    Sinkhorn sinkhorn;
    LinearAssignment assignment;
};

}  // namespace pocketregister_native
