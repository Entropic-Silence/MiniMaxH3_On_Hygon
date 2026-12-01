"""Build the final image-grid dispatcher and exercise its eight-rank ABI on the host."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "candidates/qwen-vision-nonlinears"


def verified(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected source {path}")
    return data.decode()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Missing or repeated source fragment: {old}")
    return source.replace(old, new)


def build(restored):
    layout = json.loads((HERE / "actual-layout.json").read_bytes())
    if layout["image_grid_thw"] != [[1, 58, 48]] or layout["vision_tokens"] != 696:
        raise ValueError("Unexpected visual input geometry")
    src = verified(BASE / "welford_dispatch.cpp", "bd17c60461802f49a2438b434c808b8a7388a29ce891ed71969cb951e9ed5875")
    src = replace_once(src, "Shape{216, 4608}", "Shape{696, 4608}")
    src = replace_once(src, "Shape{864, 1152}", "Shape{2784, 1152}")
    test = verified(BASE / "verify_welford_dispatch.cpp", "c1e3736291054e797c158a566f54cc03d47a0942830fbf2b3e66543901a5be3c")
    test = replace_once(test, "(width == 4608 ? 216 : 864)", "(width == 4608 ? 696 : 2784)")
    test = replace_once(test, "rows = layer < 55 ? 864 : 216", "rows = layer < 55 ? 2784 : 696")
    test = replace_once(test, "            apply(x,weight,bias,1.e-5f);", """
            apply(x,weight,bias,1.e-5f);
            for (size_t other_rows : {width == 1152 ? 864u : 216u, width == 1152 ? 2304u : 576u}) {
                y = tensor(&output,{other_rows,width},{static_cast<Stride>(width),1});
                apply(tensor(&input,{other_rows,width},{static_cast<Stride>(width),1}),weight,bias);
            }
            y = tensor(&output,{rows,width},{static_cast<Stride>(width),1});""")
    test = replace_once(test, "(enabled ? 7 : 8)*464", "(enabled ? 9 : 10)*464")
    stubs = verified(BASE.parent / "qwen-vision-parity/verify_fc1_dispatch.cpp",
                     "e553f5748c958bb7c426598181d3ca9a8c11355be2fa719edc565992fb010035")
    flags = ["g++", "-std=c++17", "-O2", "-D_GLIBCXX_USE_CXX11_ABI=1",
             "-I" + str(restored.resolve() / "h3-extreme/InfiniCore/include")]
    binary = HERE / "libh3_final_norm.so"
    with TemporaryDirectory() as temp:
        d = Path(temp)
        (d / "final_norm.cpp").write_text(src)
        (d / "verify.cpp").write_text(test)
        (d / "released_tensor_stubs.inc").write_text(stubs.split("bool TensorImpl::is_contiguous()", 1)[0] + "}\n")
        subprocess.run([*flags, "-shared", "-fPIC", "final_norm.cpp", "-o", str(binary)], cwd=d, check=True)
        subprocess.run([*flags, "-rdynamic", "verify.cpp", "-ldl", "-o", "verify"], cwd=d, check=True)
        subprocess.run([str(d / "verify"), str(binary)], cwd=d, check=True)
    print(binary.name, hashlib.sha256(binary.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("restored", type=Path)
    build(parser.parse_args().restored)
