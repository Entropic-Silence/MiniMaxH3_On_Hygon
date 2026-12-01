"""Build the optional eight-rank DiT finalization path on the current combined release."""
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adaln-pack"))
from build_refiner_modulation import install_modulation, install_refiner, qkv

BASE = "ba8355f3c94abd3c364e08abc284a9700b747b2a9e5f85ff31a90cee267f3ab6"
PINS = {
    "infer_engine.cpp": "2155d2082c14352137b1b78f871e968b20eae93c7e30495567b9b12fd1325ae5",
    "rank_worker.cpp": "48c3f453822535d5a5e007ae010dd87f66ca301c83ba2c539a90443dc99a418c",
    "rank_worker.hpp": "7fdbf4b02941233050d5be1cd73af05cd155211b40bf4c19f8c4d37d4c418400",
}


def replace(path, before, after):
    value = path.read_text()
    if value.count(before) != 1:
        raise ValueError(f"Expected one {before[:65]!r} in {path}")
    path.write_text(value.replace(before, after))


def modify(work):
    folder = work / "csrc/engine"
    for name, expected in PINS.items():
        if qkv.sha(folder / name) != expected:
            raise ValueError(f"Wrong restored source {name}")
    header = folder / "rank_worker.hpp"
    worker = folder / "rank_worker.cpp"
    engine = folder / "infer_engine.cpp"
    shutil.copyfile(HERE / "rank_finalize.hpp", folder / "h3_rank_finalize.hpp")
    declaration = "    void process_weights_after_loading();"
    replace(header, declaration, declaration + "\n    void begin_process_weights_after_loading();")
    start = worker.read_text().index("void RankWorker::process_weights_after_loading() {")
    stop = worker.read_text().index("    // Wait for job completion", start)
    original_submit = worker.read_text()[start:stop]
    replace(worker, original_submit,
            original_submit.replace("RankWorker::process_", "RankWorker::begin_process_")
            + "}\n\nvoid RankWorker::process_weights_after_loading() {\n"
              "    begin_process_weights_after_loading();\n")
    anchor = '#include "infer_engine.hpp"'
    replace(engine, anchor, anchor + '\n#include "h3_rank_finalize.hpp"\n#include <chrono>\n'
            '#include <cstdio>\n#include <cstdlib>\n#include <cstring>')
    original = """    // Process the weights after loading on all workers
    for (auto &worker : workers_) {
        worker->process_weights_after_loading();
    }"""
    replacement = """    const char *mode = std::getenv("H3_DIT_RANK_FINALIZE");
    const bool parallel = mode && std::strcmp(mode, "parallel") == 0;
    bool trial = (parallel || (mode && std::strcmp(mode, "serial") == 0))
        && workers_.size() == 8 && model_config_->get<std::string>("model_type") == "minimax_h3"
        && model_config_->get<size_t>("hidden_size") == 5376
        && model_config_->get_dtype() == infinicore::DataType::BF16;
    if (trial) {
        for (int rank = 0; rank < 8; ++rank) {
            const auto info = communication_group_.get_rank_info(rank);
            trial = trial && info.world_size == 8 && info.pp_size == 1
                && info.device.getType() == infinicore::Device::Type::HYGON
                && info.device.getIndex() == rank;
        }
    }
    using clock = std::chrono::steady_clock;
    auto begin = trial ? clock::now() : clock::time_point{};
    if (trial && parallel) {
        h3_trial::finalize_parallel(workers_);
    } else {
        for (auto &worker : workers_) {
            worker->process_weights_after_loading();
        }
    }
    if (trial) {
        double seconds = std::chrono::duration<double>(clock::now() - begin).count();
        std::fprintf(stderr, "H3_DIT_RANK_FINALIZE {\\"parallel\\":%s,\\"ranks\\":8,\\"preprocess_seconds\\":%.9f}\\n",
                     parallel ? "true" : "false", seconds);
    }"""
    replace(engine, original, replacement)


def main():
    original = qkv.build_extension
    baseline = HERE.parent / "adaln-pack/refiner-modulation-qkv.zip"
    with zipfile.ZipFile(baseline) as z:
        import hashlib
        if (json.loads(z.read("build.json"))["sha256"] != BASE or
                hashlib.sha256(z.read(qkv.MODULE)).hexdigest() != BASE):
            raise ValueError("Unexpected combined binary archive")

    def build(tree, work, *args):
        modify(work)
        install_refiner(work)
        install_modulation(work)
        binary, info = original(tree, work, *args)
        if not {"h3_modulation_packs", "h3_refiner_count"} <= qkv.symbols(binary, "--defined-only"):
            raise ValueError("Missing published release functionality")
        if b"H3_DIT_RANK_FINALIZE" not in binary.read_bytes():
            raise ValueError("Missing experiment selector")
        return binary, info

    sys.argv.append("--sequence-only")
    with patch.object(qkv, "build_extension", build):
        qkv.main()


if __name__ == "__main__":
    main()
