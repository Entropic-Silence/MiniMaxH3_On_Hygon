"""Build clock-only instrumentation against the source of the current combined-block binary."""
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adaln-pack"))
from build_refiner_modulation import install_modulation, install_refiner, qkv


def instrument(work):
    path = work / "csrc/engine/infer_engine.cpp"
    src = path.read_text()
    anchor = "void InferEngine::process_weights_after_loading() {"
    before = """namespace {
thread_local uint64_t h3_weight_clock[18] = {};
uint64_t load_clock() {
    struct timespec t;
    if (::clock_gettime(CLOCK_MONOTONIC, &t) != 0) return 0;
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}
}
extern "C" __attribute__((visibility("default"))) uint64_t h3_weight_clock_ns(int i) {
    return i >= 0 && i < 18 ? h3_weight_clock[i] : 0;
}
"""
    original = """    for (auto &worker : workers_) {
        worker->process_weights_after_loading();
    }
    weights_finalized_ = true;
    this->compile();"""
    measured = """    const bool eight_ranks = workers_.size() == 8;
    std::fill(std::begin(h3_weight_clock), std::end(h3_weight_clock), 0);
    size_t i = 0;
    for (auto &worker : workers_) {
        if (eight_ranks) h3_weight_clock[i++] = load_clock();
        worker->process_weights_after_loading();
        if (eight_ranks) h3_weight_clock[i++] = load_clock();
    }
    weights_finalized_ = true;
    if (eight_ranks) h3_weight_clock[16] = load_clock();
    this->compile();
    if (eight_ranks) h3_weight_clock[17] = load_clock();"""
    if src.count(anchor) != 1 or src.count(original) != 1:
        raise ValueError("Unexpected weight finalization implementation")
    path.write_text("#include <ctime>\n#include <iterator>\n" + src.replace(anchor, before + anchor).replace(original, measured))


if __name__ == "__main__":
    build_extension = qkv.build_extension

    def build(tree, work, *args):
        install_refiner(work)
        install_modulation(work)
        instrument(work)
        binary, info = build_extension(tree, work, *args)
        required = {"h3_refiner_count", "h3_column_qkv_count", "h3_modulation_packs", "h3_weight_clock_ns"}
        if not required <= qkv.symbols(binary, "--defined-only"):
            raise ValueError("Missing weight timing or native dispatch counters")
        return binary, info

    sys.argv.append("--sequence-only")
    with patch.object(qkv, "build_extension", build):
        qkv.main()
