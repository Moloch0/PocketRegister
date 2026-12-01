#pragma once

#include "cost_buffer.hpp"

#include "types.hpp"

#include <optional>
#include <vector>

namespace pocketregister_native {

struct SinkhornResult {
    int iterations = 0;
    std::optional<double> marginal_error;
};

struct ScaledPlanRow {
    const double* kernel;
    const double* column_scale;
    const double* column_entropy;
    const double* column_reference;
    double row_scale;
    double row_max;
    double row_entropy;
    double epsilon;

    double mass(std::size_t column) const {
        return (kernel[column] * column_scale[column]) * row_scale;
    }
};

class Sinkhorn {
public:
    void resize(std::size_t count);
    void reset();
    SinkhornResult solve(
        const CostBuffer& costs,
        const TransportRefinement& config);
    bool scaled() const { return scaled_; }
    ScaledPlanRow scaled_row(std::size_t row) const;
    const double* materialize_log_row(
        std::size_t row, const double* costs, double& entropy);
    const double* log_plan_row(std::size_t row) const {
        return kernel_.data() + row * row_scale_.size();
    }

private:
    std::optional<SinkhornResult> solve_scaled(
        const CostBuffer& costs, int iterations, double tolerance);
    SinkhornResult solve_log(
        const CostBuffer& costs, int iterations, double tolerance);
    void multiply_rows();
    void multiply_columns();

    std::vector<double> row_potential_;
    std::vector<double> column_potential_;
    std::vector<double> row_scale_;
    std::vector<double> column_scale_;
    std::vector<double> row_sum_;
    std::vector<double> row_max_;
    std::vector<double> row_entropy_;
    std::vector<double> column_reference_;
    std::vector<double> column_entropy_;
    std::vector<double> column_max_;
    std::vector<double> column_work_;
    std::vector<double> kernel_;
    double epsilon_ = 1;
    bool scaled_ = false;
};

}  // namespace pocketregister_native
