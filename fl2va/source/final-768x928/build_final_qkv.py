"""Rebuild the 3447-row host descriptor adapter and exercise its ABI with the released headers."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from install_final_shape import DSO


def symbols(path, kind):
    lines = subprocess.check_output(["nm", "-D", kind, str(path)], text=True).splitlines()
    return {line.split()[-1].split("@")[0] for line in lines if line.strip()}


def build(restored, output):
    src = restored / "h3-extreme"
    core = src / "InfiniCore"
    source = Path(__file__).resolve().parent.parent / "candidates/pod-gemm"
    flags = ["g++", "-O2", "-std=c++17", "-DH3_QKV_ROWS=3447", "-I" + str(core / "include")]
    with TemporaryDirectory() as tmp:
        dso = Path(tmp) / "libh3_final_qkv.so"
        subprocess.run([*flags, "-DH3_QKV_PREPACKED", "-fPIC", "-shared", source / "qkv_layout.cpp", "-o", dso], check=True)
        needs = {s for s in symbols(dso, "--undefined-only") if "infini" in s}
        exports = set.union(*(symbols(restored / name, "--defined-only") for name in
                            ("gemm-lengths-v1/lib/libinfiniop.so", "attention-identity-default-v1/lib/libinfinicore_cpp_api.so")))
        assert needs and needs <= exports and hashlib.sha256(dso.read_bytes()).hexdigest() == DSO
        probe = Path(tmp) / "check"
        subprocess.run([*flags, "-rdynamic", "-I" + str(core / "src"), "-I" + str(src / "InfiniLM/third_party/spdlog/include"),
                        "-I" + str(src / "InfiniLM/third_party/json/include"), source / "verify_qkv_startup.cpp",
                        core / "src/infiniop/tensor_descriptor.cc", core / "src/infinicore/device.cc", "-ldl",
                        "-o", probe], check=True)
        subprocess.run([probe, dso], check=True)
        output.write_bytes(dso.read_bytes())
    return len(needs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("restored", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print("Verified release ABI symbols", build(args.restored, args.output))
