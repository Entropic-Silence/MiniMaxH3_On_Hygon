#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/quantization/none_quantization.hpp"
#include "infinicore/ops/linear.hpp"
#include <array>
#include <atomic>

namespace infinilm::models::minimax_h3 {
namespace {
struct DownCounts {
    std::atomic<int> layers{0}, formal{0};
};
std::array<DownCounts, 8> down_counts;

class PackedDownProjection final : public quantization::NoneQuantization {
public:
    infinicore::Tensor forward(const quantization::ParamsMap &params, const infinicore::Tensor &input,
                               bool has_bias, float alpha) const override {
        auto packed = params.at("weight")->permute({1, 0});
        if (has_bias || !packed->is_contiguous())
            throw std::runtime_error("Invalid H3 feed-forward output weight layout");
        if (input->ndim() > 1 && input->numel() / input->size(input->ndim() - 1) == 1107)
            down_counts.at(packed->device().getIndex()).formal.fetch_add(1, std::memory_order_relaxed);
        return infinicore::op::linear_packed(input->contiguous(), packed, std::nullopt, alpha);
    }
};

class PackedDownLinear final : public layers::linear::RowParallelLinear {
public:
    PackedDownLinear(size_t inputs, size_t outputs, const infinicore::DataType &dtype,
                     const infinicore::Device &device)
        : RowParallelLinear(inputs, outputs, std::make_shared<PackedDownProjection>(), false, dtype, device) {
        // The checkpoint loader sees [output,input]. Its writes fill [input,output] storage.
        auto weight = this->weight()->view({inputs, outputs})->permute({1, 0});
        parameters_.at("weight") = infinicore::nn::Parameter(weight, 1, 0, 1);
        down_counts.at(device.getIndex()).layers.fetch_add(1, std::memory_order_relaxed);
    }
};
}
}

extern "C" __attribute__((visibility("default"))) int h3_sequence_down_count(int rank, int field) {
    const auto &counts = infinilm::models::minimax_h3::down_counts;
    if (rank < 0 || static_cast<size_t>(rank) >= counts.size()) return -1;
    return field == 0 ? counts[rank].layers.load() : field == 1 ? counts[rank].formal.load() : -1;
}
