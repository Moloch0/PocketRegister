#pragma once

#include "types.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <utility>

namespace pocketregister_native::binding_detail {

namespace py = pybind11;

template <typename T>
using CArray = py::array_t<T, py::array::c_style | py::array::forcecast>;
using Coordinates = CArray<double>;

std::size_t pair_size(const Coordinates& source, const Coordinates& target);
std::pair<std::size_t, std::size_t> pair_shape(
    const Coordinates& source, const Coordinates& target);
Objective read_objective(const py::dict& options);
Initialization read_initialization(const py::dict& options);
TransportOptions read_transport_options(const py::dict& options);
SearchOptions read_search_options(const py::dict& options);
LandscapeOptions read_landscape_options(const py::dict& options);

}  // namespace pocketregister_native::binding_detail
