"""Build the sequence-QKV extension with explicit per-request text-refiner output slots."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pod-gemm"))
import build_column_qkv as qkv


def replace(path, anchor, value):
    source = path.read_text()
    if source.count(anchor) != 1:
        raise ValueError(f"Expected one copy of {anchor!r} in {path}")
    path.write_text(source.replace(anchor, value))


def modify(work):
    c = work / "csrc"
    replace(c / "engine/rank_worker.hpp", "        float top_p{1};", """        float top_p{1};
        std::vector<infinicore::Tensor> h3_refiner_slots{};
        bool h3_refiner_ready{false};""")
    replace(c / "models/infinilm_model.hpp", "        bool sample_all_positions{false};",
            """        bool sample_all_positions{false};
        std::optional<infinicore::Tensor> h3_refiner_slot{};
        bool h3_refiner_ready{false};""")
    replace(c / "engine/infer_engine.cpp", "        sample_all_positions};", """        sample_all_positions};
    if (!h3_refiner_slots.empty()) {
        auto rank = device.getIndex();
        if (rank >= h3_refiner_slots.size() || h3_refiner_slots[rank]->device() != device)
            throw std::runtime_error("Invalid device for H3 refiner output");
        input.h3_refiner_slot = h3_refiner_slots[rank];
        input.h3_refiner_ready = h3_refiner_ready;
    }""")
    anchor = '        .def_readwrite("text_indices", &InferEngine::Input::text_indices)'
    replace(c / "pybind11/engine/engine.hpp", anchor, anchor + """
        .def_readwrite("h3_refiner_slots", &InferEngine::Input::h3_refiner_slots)
        .def_readwrite("h3_refiner_ready", &InferEngine::Input::h3_refiner_ready)""")
    path = c / "models/minimax_h3/minimax_h3_transformer.cpp"
    anchor = '#include "minimax_h3_transformer.hpp"'
    replace(path, anchor, anchor + '''
#include <array>
#include <atomic>
namespace {
std::array<std::array<std::atomic<int>, 2>, 8> h3_refiner_calls{};
}
extern "C" __attribute__((visibility("default"))) int h3_refiner_count(int rank, int reused) {
    if (rank < 0 || rank >= 8 || reused < 0 || reused > 1) return -1;
    return h3_refiner_calls[rank][reused].load();
}''')
    anchor = """    auto context_embeds = linear_forward(context_embedder_, text_input);
    auto text_embeds = token_refiner_->forward(context_embeds);"""
    replace(path, anchor, """    infinicore::Tensor context_embeds, text_embeds;
    auto slot = input.h3_refiner_slot;
    if (slot && (!sequence_parallel_ || sp_size_ != 8 || infinicore::context::isGraphRecording() ||
                 (*slot)->shape() != infinicore::Shape{1, text_input->size(1), hidden_size_} ||
                 (*slot)->device() != text_input->device() || (*slot)->dtype() != dtype_ ||
                 !(*slot)->is_contiguous()))
        throw std::runtime_error("Invalid request-scoped H3 text-refiner output");
    if (slot && input.h3_refiner_ready && !tracing_enabled()) {
        text_embeds = *slot;
        ++h3_refiner_calls[sp_rank_][1];
    } else {
        context_embeds = linear_forward(context_embedder_, text_input);
        text_embeds = token_refiner_->forward(context_embeds);
        if (slot) {
            (*slot)->copy_from(text_embeds);
            ++h3_refiner_calls[sp_rank_][0];
        }
    }""")
    anchor = '    trace_tensor("context_embeds", context_embeds);'
    replace(path, anchor, '    if (context_embeds) trace_tensor("context_embeds", context_embeds);')


if __name__ == "__main__":
    build = qkv.build_extension
    def build_modified(tree, work, *args):
        modify(work)
        binary, info = build(tree, work, *args)
        if "h3_refiner_count" not in qkv.symbols(binary, "--defined-only"):
            raise ValueError("Missing refiner counter")
        return binary, info
    sys.argv.append("--sequence-only")
    with patch.object(qkv, "build_extension", build_modified):
        qkv.main()
