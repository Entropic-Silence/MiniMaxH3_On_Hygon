"""Specialize the audited host dispatcher to the historical Qwen visual row counts."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


HERE=Path(__file__).resolve().parent
SOURCE_SHA="bd17c60461802f49a2438b434c808b8a7388a29ce891ed71969cb951e9ed5875"
TEST_SHA="c1e3736291054e797c158a566f54cc03d47a0942830fbf2b3e66543901a5be3c"
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def substitute(text,old,new):
    if text.count(old)!=1:raise ValueError(f"Unexpected bridge anchor: {old}")
    return text.replace(old,new)


def build(restored,destination):
    previous=HERE/"welford_dispatch.cpp"; witness=HERE/"verify_welford_dispatch.cpp"
    if sha(previous)!=SOURCE_SHA or sha(witness)!=TEST_SHA:raise ValueError("Unexpected POD bridge or test")
    current=substitute(previous.read_text(),"Shape{216, 4608}","Shape{576, 4608}")
    current=substitute(current,"Shape{864, 1152}","Shape{2304, 1152}")
    checks=substitute(witness.read_text(),"(width == 4608 ? 216 : 864)","(width == 4608 ? 576 : 2304)")
    checks=substitute(checks,"rows = layer < 55 ? 864 : 216","rows = layer < 55 ? 2304 : 576")
    anchor="            apply(x,weight,bias,1.e-5f);"
    checks=substitute(checks,anchor,anchor+"""
            // A fully matching POD input/output pair must remain on the previous implementation.
            const size_t small_rows = width == 1152 ? 864 : 216;
            y = tensor(&output,{small_rows,width},{static_cast<Stride>(width),1});
            apply(tensor(&input,{small_rows,width},{static_cast<Stride>(width),1}),weight,bias);
            y = tensor(&output,{rows,width},{static_cast<Stride>(width),1});""")
    checks=substitute(checks,"(enabled ? 7 : 8)*464","(enabled ? 8 : 9)*464")
    checks=substitute(checks,"seven released fallbacks per pair","eight released fallbacks per pair including POD")
    flags=["g++","-std=c++17","-O2","-D_GLIBCXX_USE_CXX11_ABI=1","-I"+str(restored/"h3-extreme/InfiniCore/include")]
    with TemporaryDirectory() as tmp:
        folder=Path(tmp); cpp=folder/"welford_historical.cpp";cpp.write_text(current)
        stubs=HERE.parent/"qwen-vision-parity/verify_fc1_dispatch.cpp"
        if sha(stubs)!="e553f5748c958bb7c426598181d3ca9a8c11355be2fa719edc565992fb010035":raise ValueError("Unknown tensor fixture")
        (folder/"released_tensor_stubs.inc").write_text(stubs.read_text().split("bool TensorImpl::is_contiguous()",1)[0]+"}\n")
        test=folder/"verify.cpp";test.write_text(checks)
        subprocess.run([*flags,"-fPIC","-shared",str(cpp),"-o",str(destination)],check=True)
        exe=folder/"check"
        subprocess.run([*flags,"-rdynamic",str(test),"-ldl","-o",str(exe)],check=True)
        subprocess.run([str(exe),str(destination.resolve())],check=True)
    return sha(destination)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("restored",type=Path);p.add_argument("output",type=Path);args=p.parse_args()
    print(build(args.restored,args.output))
