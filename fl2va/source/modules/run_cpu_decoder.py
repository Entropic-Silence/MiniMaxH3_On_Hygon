"""Compare the released VAE load with direct CPU-to-pinned BF16 conversion."""
from contextlib import contextmanager
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import sys
import time
from unittest.mock import patch


EXPECTED_COUNT = 584
EXPECTED_BYTES = 4847061008


def keep_decoder_on_cpu(vae, device, dtype):
    """Scope the exception to the two initial VAE moves in the resident CLI."""
    import torch

    decoder = vae.decoder
    if "to" in vars(vae) or "_apply" in vars(decoder):
        raise ValueError("Unexpected custom transfer on the loaded video VAE")
    original = vae.to
    moves = [dict(device=device), dict(device=device, dtype=dtype)]
    tensors = [*decoder.parameters(), *decoder.buffers()]
    if not tensors or any(t.device.type != "cpu" for t in tensors):
        raise ValueError("The loaded decoder must still reside on CPU")
    vae._h3_cpu_moves = 0

    def move(*args, **kwargs):
        index = vae._h3_cpu_moves
        try:
            if args or kwargs != moves[index]:
                raise ValueError(f"Unexpected VAE placement arguments: {args}, {kwargs}")
            # All siblings receive exactly the released device and casting operations.
            with patch.object(decoder, "_apply", lambda *a, **kw: decoder):
                result = original(**kwargs)
            vae._h3_cpu_moves += 1
        except BaseException:
            del vae.to
            raise
        if vae._h3_cpu_moves == len(moves):
            del vae.to
        return result

    vae.to = move


@contextmanager
def on_load():
    import torch
    from diffusers import ModularPipeline

    original = ModularPipeline.load_components

    def load(pipe, *args, **kwargs):
        result = original(pipe, *args, **kwargs)
        dev = torch.device(pipe._execution_device)
        q = pipe.text_encoder._residency
        if kwargs.get("workflow") != "t2va" or not q.coexist or len(q.devices) != 8 or dev.type != "cuda":
            raise ValueError("Expected the eight-card resident video pipeline")
        keep_decoder_on_cpu(pipe.vae, dev, torch.bfloat16)
        return result

    with patch.object(ModularPipeline, "load_components", load):
        yield


def cpu_weights(decoder, *, pin=True):
    import torch
    tensors = [*decoder.parameters(), *decoder.buffers()]
    destinations = {}
    with torch.no_grad():
        for t in tensors:
            if t.device.type != "cpu" or not t.is_contiguous() or t.requires_grad or t.is_complex():
                raise ValueError("Unexpected CPU decoder tensor layout")
            dtype = torch.bfloat16 if t.is_floating_point() else t.dtype
            dst = torch.empty_like(t, dtype=dtype, device="cpu", pin_memory=pin)
            dst.copy_(t)
            destinations[id(t)] = dst
        decoder._apply(lambda t: destinations[id(t)])
    return decoder


def fingerprint(decoder):
    import torch
    h = hashlib.sha256()
    count = nbytes = 0
    for name, t in [*decoder.named_parameters(), *decoder.named_buffers()]:
        if t.device.type != "cpu" or not t.is_contiguous():
            raise ValueError(f"Unexpected host weight at {name}")
        h.update(json.dumps([name, str(t.dtype), list(t.shape)], separators=(",", ":")).encode() + b"\n")
        view = t.detach().reshape(-1).view(torch.uint8).numpy()
        h.update(memoryview(view))
        count += 1
        nbytes += view.nbytes
    return dict(sha256=h.hexdigest(), tensors=count, nbytes=nbytes)


def host_stage(vae, original, enabled):
    import atexit
    start = time.perf_counter()
    if enabled:
        if getattr(vae, "_h3_cpu_moves", 0) != 2 or "to" in vars(vae):
            raise ValueError("Missing one of the resident CLI's initial VAE moves")
        host = cpu_weights(vae.decoder)
    else:
        host = original(vae.decoder)
    elapsed = time.perf_counter() - start
    if not all(t.is_pinned() for t in [*host.parameters(), *host.buffers()]):
        raise ValueError("Incomplete pinned weight staging")
    # Read the 4.8 GB payload after model and media timings have finished.
    def report():
        record = fingerprint(host)
        print("H3_CPU_DECODER", json.dumps(dict(**record, cpu_first=enabled, staging_seconds=elapsed)), flush=True)
    atexit.register(report)
    return host


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected installed implementation at {old!r}")
    return source.replace(old, new)


def configure(modules, enabled):
    decoder = modules / "minimax_h3_vae_parallel.py"
    source = decoder.read_text()
    old = "        self.host_decoder = _pin_module(vae.decoder) if staged else None"
    source = replace_once(source, old, "        from ._h3_cpu_decoder_trial import host_stage\n"
                          f"        self.host_decoder = host_stage(vae, _pin_module, {enabled!r}) if staged else None")
    changes = {decoder: source}
    if enabled:
        changes[decoder] = replace_once(source, "main = next(vae.decoder.parameters()).device",
                                        "main = next(vae.post_quant_conv.parameters()).device")
        residency = modules / "_h3_residency.py"
        anchor = "    safetensors_torch.load_file = load_file\n    try:\n        yield\n"
        changes[residency] = replace_once(residency.read_text(), anchor,
            "    from ._h3_cpu_decoder_trial import on_load\n" + anchor.replace("        yield\n",
            "        with on_load():\n            yield\n"))
    helper = modules / "_h3_cpu_decoder_trial.py"
    if helper.exists() or helper.is_symlink():
        raise FileExistsError(helper)
    for path, code in changes.items():
        compile(code, str(path), "exec")
    shutil.copyfile(__file__, helper)
    for path, code in changes.items():
        path.write_bytes(code.encode())


def install(tree, base, enabled, case):
    import run_mapped_dit
    run_mapped_dit.install(tree, base, enabled=True, case=case)
    configure(tree / "attention-identity-default-v1/python/infinilm/multimodal", enabled)


def coverage(log, arm, case):
    import run_mapped_dit
    # tqdm writes the checkpoint meter without a newline on the combined output stream.
    log = re.sub(r"(Loading checkpoint shards: *\d+%\|[^\r\n]*?\[[^\r\n\]]+\])"
                 r"(?=\[h3\.residency\] \{)", r"\1\n", log)
    info = run_mapped_dit.coverage(log, "B", case)
    report, = map(json.loads, re.findall(r"^H3_CPU_DECODER (.+)$", log, re.M))
    if (report["cpu_first"] != (arm == "B") or report["tensors"] != EXPECTED_COUNT or
            report["nbytes"] != EXPECTED_BYTES or not re.fullmatch(r"[0-9a-f]{64}", report["sha256"])
            or not math.isfinite(report["staging_seconds"]) or report["staging_seconds"] <= 0):
        raise ValueError(f"Incomplete decoder payload: {report}")
    return dict(**info, cpu_decoder=report)


if __name__ == "__main__":
    import argparse
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--case", choices=("pod", "historical"), default="pod")
    args, rest = pre.parse_known_args()
    sys.argv[1:] = rest
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    sys.path[1:1] = [str(afs / n) for n in ("h3-fl2va-sequence-release", "h3-historical-qkv-blas",
                     "h3-sequence-graph", "h3-resident-graph-native", "h3-graph-setup-schedule",
                     "h3-dit-shard-prefetch")]
    harness = afs / "h3-historical-qkv-blas/run_tile_streams.py"
    if hashlib.sha256(harness.read_bytes()).hexdigest() != "5490dbf1c6986d34a48f3fe12a394dd2bd712e0f0353d9da9a4125371efb6f14":
        raise ValueError("Unexpected full-video comparison harness")
    runpy.run_path(str(harness))["main"](partial(install, enabled=True, case=args.case),
        partial(coverage, case=args.case), control_install=partial(install, enabled=False, case=args.case), case=args.case)
    path = Path(os.environ["IFAB_OUTPUT_DIR"]) / "result.json"
    receipt = json.loads(path.read_bytes())
    hashes = {row["dispatch"]["cpu_decoder"]["sha256"] for row in receipt["runs"]}
    if len(hashes) != 1 or {row["arm"] for row in receipt["runs"]} != {"A", "B"}:
        receipt.update(stage="failed", error="Different staged decoder weights between control and candidate")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt, indent=2) + "\n")
        tmp.replace(path)
        raise ValueError(receipt["error"])
