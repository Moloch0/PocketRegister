#pragma once

#include "types.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace pocketregister_native::binding_detail {

namespace py = pybind11;

template <typename T>
using CArray = py::array_t<T, py::array::c_style | py::array::forcecast>;
using Coordinates = CArray<float>;

struct AlignmentConfig {
    ObjectiveKind objective = ObjectiveKind::rmsd;
    std::optional<double> coverage;
    std::optional<double> d0;
    std::optional<bool> relaxation;
    std::size_t beam_size = 1;
    bool profile_seed = false;
    std::size_t pca_seeds = 4;
    int tm_iterations = 8;
    double tolerance = 1e-8;
};

std::pair<std::size_t, std::size_t> pair_shape(
    const Coordinates& source, const Coordinates& target);
AlignmentConfig read_alignment_config(const py::dict& options);
std::size_t coverage_count(
    const AlignmentConfig& config,
    std::size_t source_count, std::size_t target_count,
    const std::string& context = "alignment");
std::size_t cross_seed_beam_size(const AlignmentConfig& config);
std::uint32_t relaxation_mask(
    const AlignmentConfig& config,
    std::size_t source_count, std::size_t target_count,
    std::size_t matched_count);
void restore_input_order(
    Alignment& alignment, bool swapped, std::size_t original_source_count);
py::dict public_result(
    const AlignmentConfig& config, Alignment alignment,
    std::int64_t elapsed_ns, std::size_t steps,
    std::size_t unique_assignments);

}  // namespace pocketregister_native::binding_detail
