"""Add host timestamps to the serial and parallel DiT weight-finalization paths."""
from unittest.mock import patch

import build_rank_finalize as base


def with_worker_times(work):
    base_modify(work)
    folder = work / "csrc/engine"
    header, worker, engine = (folder / name for name in ("rank_worker.hpp", "rank_worker.cpp", "infer_engine.cpp"))
    base.replace(header, "#pragma once", """#pragma once
#include <array>
#include <cstdint>
#include <ctime>
inline uint64_t h3_rank_clock_ns() {
    struct timespec t;
    if (::clock_gettime(CLOCK_MONOTONIC, &t) != 0) return 0;
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}""")
    method = "    void begin_process_weights_after_loading();"
    base.replace(header, method, method + "\n    std::array<uint64_t, 4> h3_finalize_clock{};")
    work_calls = """                    model_->process_weights_after_loading();
                    infinicore::context::syncStream();
                    infinicore::context::trimMemory();"""
    base.replace(worker, work_calls, """                    h3_finalize_clock[0] = h3_rank_clock_ns();
                    model_->process_weights_after_loading();
                    h3_finalize_clock[1] = h3_rank_clock_ns();
                    infinicore::context::syncStream();
                    h3_finalize_clock[2] = h3_rank_clock_ns();
                    infinicore::context::trimMemory();
                    h3_finalize_clock[3] = h3_rank_clock_ns();""")
    # The released QKV adapter validates all eight gfx936 devices. DTK can expose
    # those as either InfiniCore device enum; keep the existing topology/shape gates.
    base.replace(engine, "&& info.device.getType() == infinicore::Device::Type::HYGON",
                 "&& (info.device.getType() == infinicore::Device::Type::HYGON || info.device.getType() == infinicore::Device::Type::NVIDIA)")
    base.replace(engine, "    using clock = std::chrono::steady_clock;\n    auto begin = trial ? clock::now() : clock::time_point{};",
                 "    auto begin = trial ? h3_rank_clock_ns() : 0;")
    anchor = "        double seconds = std::chrono::duration<double>(clock::now() - begin).count();"
    instrument = r"""        auto end = h3_rank_clock_ns();
        double seconds = double(end - begin) / 1e9;
        std::ostringstream record;
        record << "H3_DIT_RANK_CLOCKS {\"parallel\":" << (parallel ? "true" : "false")
               << ",\"begin\":" << begin << ",\"end\":" << end << ",\"ranks\":[";
        for (size_t r = 0; r < workers_.size(); ++r) {
            const auto &t = workers_[r]->h3_finalize_clock;
            if (r) record << ",";
            record << "[" << r << "," << t[0] << "," << t[1] << "," << t[2] << "," << t[3] << "]";
        }
        record << "]}\n";
        std::fputs(record.str().c_str(), stderr);"""
    base.replace(engine, anchor, instrument)
    base.replace(engine, '#include "h3_rank_finalize.hpp"', '#include "h3_rank_finalize.hpp"\n#include <sstream>')


base_modify = base.modify
if __name__ == "__main__":
    with patch.object(base, "modify", with_worker_times):
        base.main()
