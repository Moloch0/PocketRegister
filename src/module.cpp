#include "pocketregister/bindings.hpp"

#include <pybind11/pybind11.h>

namespace py = pybind11;

PYBIND11_MODULE(_core, module) {
    module.doc() = "PocketRegister native point-set registration core";
    module.attr("NATIVE_API_VERSION") = 1;
    pocketregister_native::bind(module);
}
