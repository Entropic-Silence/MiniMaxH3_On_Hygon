"""Write the 50 local AdaLN projections directly into one all-gather buffer."""
from pathlib import Path
import sys
from textwrap import indent
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pod-gemm"))
import build_column_qkv as qkv


def replace(path, anchor, new):
    src = path.read_text()
    if src.count(anchor) != 1:
        raise ValueError(f"Unexpected modulation implementation near {anchor[:64]}")
    path.write_text(src.replace(anchor, new))


def modify(work):
    model = work / "csrc/models/minimax_h3/minimax_h3_transformer.cpp"
    header = model.with_suffix(".hpp")
    anchor = "    infinicore::Tensor forward_local(const infinicore::Tensor &activated) const;"
    replace(header, anchor, anchor + """
    bool supports_packed_send(size_t inputs, size_t columns) const;
    void project_into(const infinicore::Tensor &out, const infinicore::Tensor &activated) const;""")
    anchor = "infinicore::Tensor\nMiniMaxH3AdaLNProjection::forward_local("
    replace(model, anchor, """bool MiniMaxH3AdaLNProjection::supports_packed_send(size_t inputs, size_t columns) const {
    const auto weight = linear_->weight();
    return weight->dtype() == infinicore::DataType::BF16 && weight->is_contiguous()
        && weight->shape() == infinicore::Shape{columns, inputs} && linear_->has_bias()
        && linear_->bias()->shape() == infinicore::Shape{columns};
}

void MiniMaxH3AdaLNProjection::project_into(const infinicore::Tensor &out,
                                             const infinicore::Tensor &activated) const {
    infinicore::op::linear_(out, activated, linear_->weight(), linear_->bias(), linear_->alpha());
}

""" + anchor)
    anchor = '#include "minimax_h3_transformer.hpp"'
    replace(model, anchor, anchor+"""
#include <algorithm>
#include <array>
#include <atomic>
#include <infinicore/ops/linear.hpp>
namespace { std::array<std::atomic<unsigned>, 8> modulation_packs{}; }
extern "C" __attribute__((visibility("default"))) unsigned h3_modulation_packs(int rank) {
    return rank >= 0 && rank < 8 ? modulation_packs[rank].load(std::memory_order_relaxed) : 0;
}""")
    src = model.read_text()
    begin = src.index("        std::vector<infinicore::Tensor> locals(blocks);")
    end = src.index("        for (auto &modulation : modulations)", begin)
    original = src[begin:end]
    new = """        const auto mode = std::getenv("H3_ADALN_PACKED_SEND");
        const size_t ranks = first->tp_size();
        const size_t columns = H3_MODALITY_COUNT * 6 * hidden_size_ / ranks;
        const bool direct = mode && std::strcmp(mode, "1") == 0 && sequence_parallel_
            && ranks == 8 && sp_size_ == 8 && blocks == 50 && hidden_size_ == 5376
            && activated->dtype() == infinicore::DataType::BF16 && activated->ndim() == 2
            && activated->size(1) == 2688 && activated->is_contiguous()
            && !global_state::get_infinilm_config().pre_transpose
            && std::all_of(transformer_blocks_.begin(), transformer_blocks_.end(), [&](const auto &block) {
                   return block->adaln_projection()->supports_packed_send(activated->size(1), columns);
               });
        if (direct) {
            auto send = infinicore::Tensor::empty({blocks, rows, columns}, activated->dtype(), activated->device());
            for (size_t block = 0; block < blocks; ++block) {
                auto out = send->narrow({{0, block, 1}})->view({rows, columns});
                transformer_blocks_[block]->adaln_projection()->project_into(out, activated);
            }
            auto gathered = infinicore::op::distributed::allgather(send, ranks, first->communicator())
                                ->view({ranks, blocks, rows, columns});
            auto ordered = gathered->permute({1, 2, 0, 3})->contiguous()
                                   ->view({blocks, rows, ranks * columns});
            modulations.resize(blocks);
            for (size_t block = 0; block < blocks; ++block)
                modulations[block] = ordered->narrow({{0, block, 1}})->view({rows, ranks * columns});
            modulation_packs[sp_rank_].fetch_add(1, std::memory_order_relaxed);
        } else {
""" + indent(original, "    ") + "        }\n"
    replace(model, original, new)


if __name__ == "__main__":
    original = qkv.build_extension
    def build(tree, work, *args):
        modify(work)
        binary, info = original(tree, work, *args)
        if "h3_modulation_packs" not in qkv.symbols(binary, "--defined-only"):
            raise ValueError("Missing modulation counter")
        return binary, info
    sys.argv.append("--sequence-only")
    with patch.object(qkv, "build_extension", build):
        qkv.main()
