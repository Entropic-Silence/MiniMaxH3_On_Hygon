"""Build and validate the POD QKV adapter with the restored release's headers."""
import argparse
from pathlib import Path
import runpy
import subprocess
import tempfile
import zipfile


def symbols(path, selection):
    lines = subprocess.check_output(["nm", "-D", selection, path], text=True).splitlines()
    return {line.split()[-1].split("@")[0] for line in lines if line.strip()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("restored", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepacked", action="store_true", help="Build the direct BLAS adapter for already packed QKV weights")
    parser.add_argument("--historical", action="store_true", help="Build the 2862-row direct BLAS adapter")
    args = parser.parse_args()
    if args.historical and not args.prepacked:
        parser.error("--historical requires --prepacked")
    here = Path(__file__).resolve().parent
    cfg = runpy.run_path(str(here / "run_qkv_pair.py"))
    libraries = [args.restored / "attention-identity-default-v1/lib/libinfinicore_cpp_api.so",
                 args.restored / "gemm-lengths-v1/lib/libinfiniop.so"]
    for path, expected in zip([*libraries, args.reference], [cfg["CORE"], cfg["INFOP"], cfg["REFERENCE"]]):
        if cfg["digest"](path) != expected:
            raise ValueError(f"Input differs from the paired experiment: {path}")
    src = args.restored / "h3-extreme"
    core = src / "InfiniCore"
    flags = ["g++", "-O2", "-std=c++17", "-I" + str(core / "include")]
    if args.historical:
        flags.append("-DH3_QKV_ROWS=2862")
    with tempfile.TemporaryDirectory() as temp:
        plugin = Path(temp) / "libh3_qkv_layout.so"
        defines = ["-DH3_QKV_PREPACKED"] if args.prepacked else []
        subprocess.run([*flags, *defines, "-fPIC", "-shared", here / "qkv_layout.cpp", "-o", plugin], check=True)
        wanted = runpy.run_path(str(here / "run_column_blas.py"))["ADAPTER"] if args.prepacked else cfg["PLUGIN"]
        if args.historical:
            wanted = runpy.run_path(str(here / "run_column_blas.py"))["HISTORICAL_ADAPTER"]
        if cfg["digest"](plugin) != wanted:
            raise ValueError("Binary differs from the screened experiment build (GCC 11.4)")
        required = {s for s in symbols(plugin, "--undefined-only") if "infini" in s}
        available = set.union(*(symbols(lib, "--defined-only") for lib in libraries))
        if not required or required - available:
            raise ValueError(f"Unresolved InfiniCore/InfiniOp symbols: {required - available}")
        fixture = Path(temp) / "verify_startup"
        subprocess.run([*flags, "-rdynamic", "-I" + str(core / "src"),
                        "-I" + str(src / "InfiniLM/third_party/spdlog/include"),
                        "-I" + str(src / "InfiniLM/third_party/json/include"),
                        here / "verify_qkv_startup.cpp", core / "src/infiniop/tensor_descriptor.cc",
                        core / "src/infinicore/device.cc", "-ldl", "-o", fixture], check=True)
        subprocess.run([fixture, plugin], check=True)
        if args.prepacked:
            args.output.write_bytes(plugin.read_bytes())
            print(f"Validated direct BLAS adapter against {len(required)} release symbols and eight descriptors")
            return
        with zipfile.ZipFile(args.output, "w") as archive:
            for name, file in [(plugin.name, plugin), ("reference.mp4", args.reference)]:
                item = zipfile.ZipInfo(name, (2026, 11, 29, 0, 0, 0))
                item.create_system = 0
                archive.writestr(item, file.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    print(f"Validated {len(required)} release symbols, eight NN descriptors and dispatcher cleanup")


if __name__ == "__main__":
    main()
