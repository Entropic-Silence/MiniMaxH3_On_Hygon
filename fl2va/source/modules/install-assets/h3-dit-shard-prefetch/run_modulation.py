"""Measure preallocated AdaLN projection outputs and layer-major collection in real FL2VA."""
from contextlib import contextmanager
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import sys


BINARY = "9232c71df5d3f145ec6526f243bfa9e00ea10275f0462079d53c52c6a560e54e"


def attach(module, manifest, enabled, expected):
    afs = Path(os.environ["IFAB_AFS_HOME"])
    hook = afs / "h3-fl2va-sequence-release/run_column_qkv.py"
    runpy.run_path(str(hook))["attach"](module, manifest, "B", expected)
    os.environ["H3_ADALN_PACKED_SEND"] = "1" if enabled else "0"


def audit(timing_class):
    import ctypes
    import _infinilm
    lib = ctypes.CDLL(_infinilm.__file__, mode=os.RTLD_NOW | os.RTLD_NOLOAD)
    count = lib.h3_modulation_packs
    count.argtypes, count.restype = [ctypes.c_int], ctypes.c_uint
    old = timing_class.measure
    @contextmanager
    def measure(report, name, *, synchronize=False):
        if name != "generation.pipeline_total":
            with old(report, name, synchronize=synchronize):
                yield
            return
        before = [count(i) for i in range(8)]
        with old(report, name, synchronize=synchronize):
            yield
        print("H3_MODULATION_PACKS", json.dumps([count(i)-n for i,n in enumerate(before)]), flush=True)
    timing_class.measure = measure


def install(tree, base, enabled, case):
    from run_column_qkv import install as install_qkv
    from run_resident_graph import install as install_graph
    here = Path(__file__).resolve()
    afs = Path(os.environ["IFAB_AFS_HOME"])
    adapters = afs / "h3-historical-qkv-blas"
    script = adapters / ("run_historical_qkv.py" if case == "historical" else "run_column_blas.py")
    so = adapters / ("libh3_historical_blas.so" if case == "historical" else "libh3_column_blas.so")
    expected = ("2756f39e8d8b3586152dc5bfc4328b0d137e1790ef1a5df5e89f0f3f08a750ee" if case == "historical"
                else "980383927e8457e8fd22f9117fb32ec71af4e4d74f27dbef89565a298d282971")
    if hashlib.sha256(so.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected per-profile BLAS adapter")
    archive = here.with_name("modulation-qkv.zip")
    if not archive.is_file():
        archive = afs / "h3-qkv-column-load/modulation-qkv.zip"
    hook = tree / "h3_modulation_hook.py"
    hook.write_text("import runpy\ndef attach(module, manifest, arm, expected):\n"
                    f"    runpy.run_path({str(here)!r})['attach'](module, manifest, {enabled!r}, expected)\n")
    install_qkv(tree, base, arm="B", archive_name=str(archive), expected_binary=BINARY,
                hook_file=hook, blas_script=script, native_entry_only=True,
                decoder_install=partial(install_graph, replay=True, from_request=True))
    target = tree / "attention-identity-default-v1/python/infinilm/multimodal/_h3_decoder_residency.py"
    src = target.read_text()
    anchor = '    print("H3_VAE_POLICY per-rank-admission", flush=True)'
    if src.count(anchor) != 1:
        raise ValueError("Unexpected resident warmup")
    src = src.replace(anchor, "    from __main__ import TimingReport\n    import runpy\n"
                      f"    runpy.run_path({str(here)!r})['audit'](TimingReport)\n"+anchor)
    compile(src, str(target), "exec")
    target.write_bytes(src.encode())


def coverage(log, arm, case):
    import run_sequence_blas
    from run_both_qkv import coverage as check_both
    from unittest.mock import patch
    tiles = ([14]*8 if case == "historical" else [7]*6+[0,0])
    with patch.object(run_sequence_blas, "SEQUENCE_BINARY", BINARY):
        result = check_both(log, tiles)
    counts, = map(json.loads, re.findall(r"^H3_MODULATION_PACKS (.+)$", log, re.M))
    calls = 49 if case == "historical" else 9
    if counts != [calls if arm == "B" else 0]*8:
        raise ValueError(f"Incomplete formal modulation coverage: {counts}")
    if case == "pod":
        result["dit_seconds"] = result["qkv"]["dit_seconds"]
    return dict(**result, packed_adaLN_steps=counts)


if __name__ == "__main__":
    import argparse
    args = argparse.ArgumentParser(add_help=False)
    args.add_argument("--case", choices=["pod","historical"], default="historical")
    opts, rest = args.parse_known_args()
    sys.argv[1:] = rest
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    sys.path[1:1] = [str(afs/n) for n in ("h3-fl2va-sequence-release","h3-sequence-graph",
                     "h3-resident-graph-native","h3-historical-qkv-blas")]
    runner = afs / "h3-historical-qkv-blas/run_tile_streams.py"
    if hashlib.sha256(runner.read_bytes()).hexdigest() != "5490dbf1c6986d34a48f3fe12a394dd2bd712e0f0353d9da9a4125371efb6f14":
        raise ValueError("Unexpected A/B harness")
    runpy.run_path(str(runner))["main"](partial(install, enabled=True, case=opts.case),
                  partial(coverage, case=opts.case), control_install=partial(install, enabled=False, case=opts.case),
                  case=opts.case)
