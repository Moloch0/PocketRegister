#pragma once

#include <pybind11/pybind11.h>

namespace pocketregister_native {

void bind_batch(pybind11::module_& alignment);

}  // namespace pocketregister_native
