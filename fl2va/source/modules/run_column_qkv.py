"""Compare the two QKV weight layouts on full eight-GPU POD requests."""
from functools import partial
import json
import os
from pathlib import Path
import re
from textwrap import indent
import zipfile


HERE = Path(__file__).resolve().parent
MODULE = "_infinilm.cpython-311-x86_64-linux-gnu.so"
ORIGINAL = "3fec839d51d2e2e3544d999ea0a9e33f785b907eadbfb76ff3322d182de48c20"
CANDIDATE = "59da5c95be1e7620bf35ca718d6337e44c762d037329a0f9a6ff1d280c514598"


def validate_uploads():
    import infinicore
    import torch
    previous = infinicore.get_device()
    previous = infinicore.device._from_infinicore_device(previous)
    if torch.cuda.device_count() != 8:
        raise ValueError("Expected eight BW1000 devices")
    # Use pinned checkpoint-like CPU tensors and reload each logical Q/K/V view.
    # Check both the logical view and its actual packed storage on each device.
    try:
        for rank in range(8):
            if torch.cuda.get_device_properties(rank).gcnArchName.split(":")[0] != "gfx936":
                raise ValueError("Expected gfx936")
            dev = infinicore.device("cuda", rank)
            infinicore.set_device(dev)
            with torch.cuda.device(rank):
                raw = torch.empty((42, 32), dtype=torch.bfloat16, device="cuda")
                logical = infinicore.from_torch(raw).view((32, 42)).permute((1, 0))
                host = torch.empty((42, 32), dtype=torch.bfloat16, pin_memory=True)
                pattern = torch.arange(host.numel()).view_as(host)
                for seed in (11, 97):
                    host.copy_((pattern * seed + rank).remainder(193) - 96)
                    for i in (2, 0, 1):
                        logical.narrow(0, 14*i, 14).copy_(infinicore.from_torch(host.narrow(0, 14*i, 14)))
                    infinicore.sync_stream()
                    if not torch.equal(raw.view(32, 42).T.cpu(), host):
                        raise ValueError(f"Q/K/V checkpoint slices differ on device {rank}")
    finally:
        infinicore.set_device(previous)


def attach(module, manifest, arm, expected_binary=CANDIDATE):
    import atexit
    import ctypes
    import hashlib
    binary = Path(module.__file__).resolve(strict=True)
    if binary != manifest.parent / MODULE:
        raise RuntimeError(f"Unexpected InfiniLM extension loaded from {binary}")
    expected = json.loads(manifest.read_bytes())["sha256"]
    if expected != expected_binary or hashlib.sha256(binary.read_bytes()).hexdigest() != expected:
        raise RuntimeError("The loaded extension differs from its build")
    lib = ctypes.CDLL(str(binary), mode=os.RTLD_NOW | os.RTLD_NOLOAD)
    count = lib.h3_column_qkv_count
    count.argtypes, count.restype = [ctypes.c_int, ctypes.c_int], ctypes.c_int
    validate_uploads()
    os.environ["H3_BW_COLUMN_QKV"] = "1" if arm == "B" else "0"
    def report():
        print("H3_COLUMN_QKV", json.dumps(dict(arm=arm, binary_sha256=expected,
              constructed=[count(i, 0) for i in range(8)], all_calls=[count(i, 1) for i in range(8)],
              pod_calls=[count(i, 2) for i in range(8)], uploads_checked=8)), flush=True)
    atexit.register(report)


def show_steps():
    from __main__ import TimingReport
    original = TimingReport.print_report

    def print_report(report, pipeline_total):
        print("H3_COLUMN_STEPS", json.dumps(report.values["compute.h3_transformer"]), flush=True)
        return original(report, pipeline_total)

    TimingReport.print_report = print_report


def install(tree, original_install, arm, blas_script=None, archive_name="column-qkv.zip",
            expected_binary=CANDIDATE, decoder_install=None, hook_file=None, native_entry_only=False):
    from run_native import digest
    original_install(tree)
    lib = tree / "attention-identity-default-v1/python/infinilm/lib"
    init = lib / "__init__.py"
    if digest(lib / MODULE) != ORIGINAL or digest(init) != "1ee3bf08720528cb2ace77a6fb9e770a74ae8c0914820265e137040337e11490":
        raise ValueError("Expected the restored InfiniLM package")
    exp = tree / ("column-qkv-experiment" if hook_file is None else Path(hook_file).stem)
    exp.mkdir()
    archive_path = HERE / archive_name
    if not archive_path.is_file():
        archive_path = Path(os.environ["IFAB_AFS_HOME"]) / "h3-qkv-column-load" / archive_name
    with zipfile.ZipFile(archive_path) as archive:
        for name in (MODULE, "build.json"):
            (exp / name).write_bytes(archive.read(name))
    manifest = exp / "build.json"
    info = json.loads(manifest.read_bytes())
    if (info["original_sha256"] != ORIGINAL or info["module"] != MODULE or info["sha256"] != expected_binary
            or digest(exp / MODULE) != expected_binary
            or info["translation_units"] != 130 or info["checked_native_symbols"] <= 0):
        raise ValueError("Invalid experimental build")
    source = init.read_text()
    anchor = "\nimport _infinilm\n"
    if source.count(anchor) != 1:
        raise RuntimeError("Unexpected InfiniLM package loader")
    # The separate experimental binary is selected only in this run's private package.
    replacement = (f"\nsys.path.insert(0, {str(exp)!r})\nimport _infinilm\n"
                   f"import runpy\nrunpy.run_path({str(Path(hook_file or __file__).resolve())!r})"
                   f"['attach'](_infinilm, Path({str(manifest)!r}), {arm!r}, {expected_binary!r})\n")
    if blas_script is not None:
        replacement += (f"runpy.run_path({str(blas_script)!r})"
                        f"['install_dispatch'](Path({str(tree)!r}), {arm!r})\n")
    if native_entry_only:
        entry = tree / "h3-extreme/InfiniLM/examples/resident/minimax_h3.py"
        replacement = (f"\nif Path(sys.argv[0]).resolve() == Path({str(entry)!r}):\n"
                       + indent(replacement.lstrip("\n"), "    ") + "else:\n    import _infinilm\n")
    source = source.replace(anchor, replacement)
    compile(source, str(init), "exec")
    init.write_text(source)
    from resident_release import SOURCES
    policy = lib.parent / "multimodal/_h3_decoder_residency.py"
    warmup = '    print("H3_VAE_POLICY per-rank-admission", flush=True)'
    original = policy.read_text()
    if digest(policy) != SOURCES[policy.name] or original.count(warmup) != 1:
        raise ValueError("Unexpected synthetic warmup entry")
    if decoder_install is not None:
        # The resident base is already installed. The decoder installer verifies
        # both pinned source files before editing either in this private tree.
        decoder_install(tree, lambda _: None)
        original = policy.read_text()
        if original.count(warmup) != 1:
            raise ValueError("Unexpected graph decoder warmup entry")
    source = original.replace(warmup, f"    import runpy\n    runpy.run_path({str(Path(__file__).resolve())!r})['show_steps']()\n" + warmup)
    compile(source, str(policy), "exec")
    policy.write_text(source)


def coverage(log, arm):
    entry, = re.findall(r"^H3_COLUMN_QKV (\{.*\})$", log, re.M)
    info = json.loads(entry)
    if info["arm"] != arm or info["uploads_checked"] != 8:
        raise ValueError(f"Incomplete native experiment: {info}")
    target = [450]*8 if arm == "B" else [0]*8
    if info["pod_calls"] != target:
        raise ValueError(f"Unexpected POD projection coverage: {info}")
    if arm == "B" and (len(set(info["constructed"])) != 1 or min(info["constructed"]) < 50):
        raise ValueError(f"Missing packed weight storage: {info}")
    if arm == "A" and (info["constructed"] != [0]*8 or info["all_calls"] != [0]*8):
        raise ValueError(f"Control exercised the alternative layout: {info}")
    steps, = re.findall(r"^H3_COLUMN_STEPS (\[.*\])$", log, re.M)
    info["dit_seconds"] = json.loads(steps)
    if len(info["dit_seconds"]) != 9 or min(info["dit_seconds"]) <= 0:
        raise ValueError("Expected all nine measured formal denoising steps")
    return info


if __name__ == "__main__":
    from run_tile_streams import main
    main(partial(install, arm="B"), coverage, control_install=partial(install, arm="A"))
