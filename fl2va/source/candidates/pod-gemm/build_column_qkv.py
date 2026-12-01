"""Build the H3 QKV experiment against the restored InfiniLM and InfiniCore source."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
MODULE = "_infinilm.cpython-311-x86_64-linux-gnu.so"
FUSED = Path("csrc/layers/linear/fused_linear.cpp")
# This source prefix appears in assertion strings in the frozen eight-GPU test binary.
REFERENCE_PREFIX = "/tmp/h3-column-build-ox5srzet"
INSERT = """
    const char *layout = std::getenv("H3_BW_COLUMN_QKV");
    const char *pipeline = std::getenv("H3_SP_PIPELINE");
    if (layout && std::strcmp(layout, "1") == 0 && pipeline && std::strcmp(pipeline, "0") == 0
        && !global_state::get_infinilm_config().pre_transpose && !quantization && !q_bias && !k_bias && !v_bias
        && dtype == infinicore::DataType::BF16 && rank_info.tp_size == 1 && rank_info.tp_rank == 0
        && hidden_size == 5376 && q_out_size_ == 7168 && k_out_size_ == 7168 && v_out_size_ == 7168
        && q_name == "to_q" && k_name == "to_k" && v_name == "to_v"
        && device.getIndex() < column_counts.size()
        && (device.getType() == infinicore::Device::Type::HYGON || device.getType() == infinicore::Device::Type::NVIDIA)) {
        // The constructor has allocated the storage and has not registered the three views yet.
        auto weight = this->weight();
        auto logical = weight->view({weight->size(1), weight->size(0)})->permute({1, 0});
        parameters_.at("weight") = infinicore::nn::Parameter(logical, 0, 0, 1);
        quantization_ = std::make_shared<ColumnMajorQKV>();
        column_counts[device.getIndex()].constructed.fetch_add(1, std::memory_order_relaxed);
    }
"""


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def symbols(path, table):
    lines = subprocess.check_output(["nm", "-D", table, path], text=True).splitlines()
    return {line.split()[-1].split("@")[0] for line in lines}


def build_extension(tree, work, target, python_include, jobs, required_symbol):
    release = tree / "attention-identity-default-v1"
    lm = tree / "h3-extreme/InfiniLM"
    sealed = release / "python/infinilm/lib" / MODULE
    includes = [tree / "pylib-shared-v1/pybind11/include", python_include,
                lm / "third_party/spdlog/include", lm / "third_party/json/single_include",
                tree / "h3-extreme/InfiniCore/include"]
    flags = ["g++", "-std=c++17", "-O3", "-fPIC", "-fvisibility=hidden", "-DNDEBUG", "-D_GLIBCXX_USE_CXX11_ABI=1",
             f"-fmacro-prefix-map={work}={REFERENCE_PREFIX}",
             *["-I"+str(p) for p in includes]]
    sources = sorted(p for p in (work / "csrc").rglob("*") if p.suffix in (".cc", ".cpp"))
    if len(sources) != 130:
        raise ValueError(f"Unexpected number of release translation units: {len(sources)}")
    def compile_file(source):
        obj = source.with_suffix(".o")
        subprocess.run([*flags, "-c", str(source), "-o", str(obj)], check=True)
        return obj
    # Expose any candidate API mismatch before building the other model backends.
    compile_file(target)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(compile_file, [p for p in sources if p != target]))
    binary = work / MODULE
    libs = [release / "lib", tree / "gemm-lengths-v1/lib", tree / "qk-fp32-v1/lib"]
    subprocess.run(["g++", "-shared", "-o", binary, *[p.with_suffix(".o") for p in sources],
                    *["-L"+str(p) for p in libs], "-linfinicore_cpp_api", "-linfiniop", "-linfinirt",
                    "-linfiniccl", "-Wl,--allow-shlib-undefined"], check=True)
    if not {"PyInit__infinilm", required_symbol} <= symbols(binary, "--defined-only"):
        raise ValueError("Missing Python entry or coverage query")
    needed = {s for s in symbols(binary, "--undefined-only") if "infini" in s}
    supplied = set()
    for path in (libs[0]/"libinfinicore_cpp_api.so", libs[1]/"libinfiniop.so",
                 libs[2]/"libinfinirt.so", libs[2]/"libinfiniccl.so"):
        supplied.update(symbols(path, "--defined-only"))
    if needed - supplied:
        raise ValueError(f"Missing native ABI symbols: {needed - supplied}")
    return binary, dict(module=MODULE, sha256=sha(binary), original_sha256=sha(sealed),
                        compiler=subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip(),
                        translation_units=len(sources), checked_native_symbols=len(needed))


def write_build(output, binary, recipe):
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in ((MODULE, binary.read_bytes()), ("build.json", json.dumps(recipe, indent=2)+"\n")):
            member = zipfile.ZipInfo(name, date_time=(2026, 11, 29, 0, 0, 0))
            archive.writestr(member, payload, compress_type=zipfile.ZIP_DEFLATED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("restored", type=Path)
    parser.add_argument("python_include", type=Path)
    parser.add_argument("output_zip", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--sequence-only", action="store_true",
                        help="Limit packed QKV weights to sequence-parallel blocks, preserving the replicated token refiner")
    parser.add_argument("--packed-down", action="store_true",
                        help="Also include an opt-in packed output projection for the sequence-parallel feed-forward layers")
    parser.add_argument("--inplace-input", action="store_true",
                        help="Include in-place scatter into the newly allocated multimodal input buffer")
    args = parser.parse_args()
    if args.packed_down and not args.sequence_only:
        parser.error("--packed-down requires --sequence-only")
    if args.inplace_input and (not args.sequence_only or args.packed_down):
        parser.error("--inplace-input requires the sequence-only QKV configuration")
    tree = args.restored.resolve(strict=True)
    release = tree / "attention-identity-default-v1"
    sealed = release / "python/infinilm/lib" / MODULE
    lm = tree / "h3-extreme/InfiniLM"
    pins = {sealed: "3fec839d51d2e2e3544d999ea0a9e33f785b907eadbfb76ff3322d182de48c20",
            lm / FUSED: "58c307f961757a44b40c2b26d53adf29e07683c38917bf5d9e520fe1bc25de22",
            lm / "csrc/models/minimax_h3/minimax_h3_transformer.cpp": "4894106b4ed2744b3be73ae03e048edf2e4b72a5acbd612f2a4eeeb171e30425",
            lm / "csrc/layers/quantization/none_quantization.cpp": "895d5391c50717b0a0e8337f8a36c95bcde5dc39558b17375b06e4688c57ac4c"}
    if any(sha(path) != digest for path, digest in pins.items()):
        raise ValueError("Restored release sources differ from the QKV baseline")
    with tempfile.TemporaryDirectory(prefix="h3-column-build-") as temp:
        work = Path(temp)
        shutil.copytree(lm / "csrc", work / "csrc")
        attention = work / "csrc/models/minimax_h3/minimax_h3_transformer.cpp"
        if args.sequence_only:
            source = attention.read_text()
            anchor = '        register_fn, nullptr, false, dtype, device, rank_info);'
            if source.count(anchor) != 1:
                raise ValueError("Unexpected MiniMax-H3 named QKV constructor")
            # The base layer maps nullptr to NoneQuantization. Passing that same
            # policy explicitly for replicated attention also excludes it from the layout override.
            source = source.replace(anchor, '        register_fn, parallel == MiniMaxH3Parallel::SEQUENCE ? nullptr\n'
                                    '            : std::make_shared<infinilm::quantization::NoneQuantization>(),\n'
                                    '        false, dtype, device, rank_info);')
            attention.write_text(source)
        if args.packed_down:
            header = HERE / "sequence_down.hpp"
            shutil.copyfile(header, attention.with_name(header.name))
            source = attention.read_text()
            anchor = "    down_proj_ = this->register_module<infinilm::layers::linear::RowParallelLinear>("
            if source.count(anchor) != 1:
                raise ValueError("Unexpected H3 feed-forward output projection")
            select = """    const char *down = std::getenv("H3_BW_PACKED_DOWN");
    if (down && std::strcmp(down, "1") == 0 && parallel == MiniMaxH3Parallel::SEQUENCE
        && rank_info.tp_rank == 0 && rank_info.tp_size == 1 && device.getIndex() < 8
        && !global_state::get_infinilm_config().pre_transpose && dtype == infinicore::DataType::BF16
        && ffn_hidden_size == 14336 && hidden_size == 5376
        && (device.getType() == infinicore::Device::Type::HYGON || device.getType() == infinicore::Device::Type::NVIDIA)) {
        down_proj_ = this->register_module<PackedDownLinear>("net.2", ffn_hidden_size, hidden_size, dtype, device);
        return;
    }
"""
            attention.write_text('#include "sequence_down.hpp"\n' + source.replace(anchor, select + anchor))
        if args.inplace_input:
            source = attention.read_text()
            anchor = "    hidden_states = infinicore::op::index_copy(\n        hidden_states, 1, input."
            scatter = "".join(anchor + f"{name}_indices.value(), {name}_embeds);\n" for name in ("text", "video", "audio"))
            if source.count(scatter) != 1:
                raise ValueError("Unexpected multimodal input packing")
            # Only this function owns the new zero buffer. Keep the original three
            # scatter launches and their order, including padding and overlapping indices.
            enable = """    const char *pack = std::getenv("H3_BW_INPLACE_INPUT");
    if (pack && std::strcmp(pack, "1") == 0 && sequence_parallel_ && sp_size_ == 8) {
"""
            inplace = scatter.replace(anchor, "        infinicore::op::index_copy_(\n            hidden_states, hidden_states, 1, input.")
            source = source.replace(scatter, enable + inplace +
                "        ++h3_pack_counts.at(sp_rank_);\n    } else {\n" +
                "".join("    " + line for line in scatter.splitlines(keepends=True)) + "    }\n")
            counters = """#include <array>
#include <atomic>
namespace { std::array<std::atomic<int>, 8> h3_pack_counts{}; }
extern "C" __attribute__((visibility("default"))) int h3_pack_count(int rank) {
    return rank >= 0 && rank < 8 ? h3_pack_counts.at(rank).load() : -1;
}
"""
            attention.write_text(counters + source)
        target = work / FUSED
        shutil.copyfile(HERE / "column_qkv.hpp", target.with_name("column_qkv.hpp"))
        old = target.read_text()
        if old.count('#include "fused_linear.hpp"') != 1 or old.count("    register_fn_ = register_fn;") != 2:
            raise ValueError("Unexpected fused projection constructors")
        new = old.replace('#include "fused_linear.hpp"', '#include "fused_linear.hpp"\n#include "column_qkv.hpp"')
        target.write_text(new.replace("    register_fn_ = register_fn;", INSERT + "\n    register_fn_ = register_fn;", 1))
        binary, build = build_extension(tree, work, target, args.python_include, args.jobs, "h3_column_qkv_count")
        recipe = dict(module=MODULE, sha256=build["sha256"], original_sha256=build["original_sha256"],
                      fused_source_sha256=sha(target), header_sha256=sha(HERE / "column_qkv.hpp"), **{
                          key: build[key] for key in ("compiler", "translation_units", "checked_native_symbols")})
        if args.sequence_only:
            recipe.update(scope="sequence_parallel", attention_source_sha256=sha(attention))
        if args.packed_down:
            if "h3_sequence_down_count" not in symbols(binary, "--defined-only"):
                raise ValueError("Missing packed feed-forward projection counter")
            recipe["down_header_sha256"] = sha(HERE / "sequence_down.hpp")
        if args.inplace_input:
            if "h3_pack_count" not in symbols(binary, "--defined-only"):
                raise ValueError("Missing in-place input packing counter")
            recipe["inplace_input"] = True
        write_build(args.output_zip, binary, recipe)
    print(json.dumps(recipe), flush=True)


if __name__ == "__main__":
    main()
