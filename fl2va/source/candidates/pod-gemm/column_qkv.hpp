#pragma once

#include "../../global_state/global_state.hpp"
#include "infinicore/ops/linear.hpp"
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>

namespace infinilm::layers::linear {
namespace {
struct ProjectionCounts {
    std::atomic<int> constructed{0}, calls{0}, pod_calls{0};
};
std::array<ProjectionCounts, 8> column_counts;

// Q, K and V retain their [output,input] shapes and register ordinary row slices.
// Checkpoint copies fill those slices directly in the GEMM's physical layout.
class ColumnMajorQKV final : public quantization::NoneQuantization {
public:
    infinicore::Tensor forward(const quantization::ParamsMap &params, const infinicore::Tensor &input,
                               bool has_bias, float alpha) const override {
        auto weight = params.at("weight");
        auto packed = weight->permute({1, 0});
        if (has_bias || !packed->is_contiguous())
            throw std::runtime_error("Invalid column-major QKV projection");
        auto &counts = column_counts.at(weight->device().getIndex());
        counts.calls.fetch_add(1, std::memory_order_relaxed);
        if (input->ndim() == 3 && input->size(0) == 1 && input->size(1) == 1107)
            counts.pod_calls.fetch_add(1, std::memory_order_relaxed);
        return infinicore::op::linear_packed(input->contiguous(), packed, std::nullopt, alpha);
    }
};
}
}

extern "C" __attribute__((visibility("default"))) int h3_column_qkv_count(int rank, int field) {
    const auto &all = infinilm::layers::linear::column_counts;
    if (rank < 0 || static_cast<size_t>(rank) >= all.size()) return -1;
    const auto &c = all[rank];
    if (field == 0) return c.constructed.load();
    if (field == 1) return c.calls.load();
    if (field == 2) return c.pod_calls.load();
    return -1;
}
