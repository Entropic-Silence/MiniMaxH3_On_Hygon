"""Reuse a per-rank refiner result only for byte-identical conditions within formal generation."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
import json
import os
from pathlib import Path
import re
import shutil
import sys
import weakref
import zipfile


REQUEST = ContextVar("h3_refiner_request", default=None)


def same_bytes(snapshot, tensor):
    import torch
    return (snapshot is not None and snapshot.shape == tensor.shape and snapshot.device == tensor.device
            and snapshot.dtype == tensor.dtype and torch.equal(snapshot.view(torch.uint8),
                                                              tensor.contiguous().view(torch.uint8)))


class Request:
    def __init__(self, runner):
        self.runner = runner
        self.snapshot = self.engine_ref = None
        self.revision = None
        self.buffers = []
        self.ready = False
        self.disabled = False

    def release(self):
        import torch
        # External native worker streams write the outputs. Keep Torch storage
        # alive until all ranks have finished, including exceptional exits.
        failures = []
        for buf in self.buffers:
            try:
                torch.cuda.synchronize(buf.device)
            except RuntimeError as exc:
                failures.append(exc)
        if failures:
            raise failures[0]
        self.buffers.clear()
        self.snapshot = self.engine_ref = None
        self.revision = None
        self.ready = False

    def forward(self, source, native_inputs):
        import torch
        import infinicore
        engine = self.runner.engine
        if (self.disabled or not torch.is_inference_mode_enabled() or not source.is_cuda or
                not self.runner._residency.coexist or source.ndim != 3 or source.size(0) != 1):
            return engine.forward_raw(None, **native_inputs)
        revision = engine._h3_weight_revision
        hit = (self.ready and self.engine_ref() is engine and revision == self.revision
               and same_bytes(self.snapshot, source))
        if not hit:
            self.release()
            try:
                self.snapshot = source.detach().clone(memory_format=torch.contiguous_format)
                self.engine_ref = weakref.ref(engine)
                self.revision = revision
                for rank in range(8):
                    self.buffers.append(torch.empty((*source.shape[:2], int(self.runner.hf_config["hidden_size"])),
                                                    device=torch.device("cuda", rank), dtype=torch.bfloat16))
            except torch.OutOfMemoryError:
                self.release()
                self.disabled = True
            if self.disabled:
                return engine.forward_raw(None, **native_inputs)
            # The snapshot was created after the runner's original Torch/native fence.
            for device in {b.device for b in self.buffers} | {self.snapshot.device}:
                torch.cuda.current_stream(device).synchronize()
        native_inputs = dict(native_inputs, encoder_hidden_states=self.runner._to_infinicore(self.snapshot))
        native_buffers = [infinicore.from_torch(buf)._underlying for buf in self.buffers]
        result = engine.forward_raw(None, **native_inputs, h3_refiner_slots=native_buffers, h3_refiner_ready=hit)
        self.ready = True
        return result


def forward(runner, source, native_inputs):
    request = REQUEST.get()
    if request is None or request.runner is not runner:
        return runner.engine.forward_raw(None, **native_inputs)
    return request.forward(source, native_inputs)


def hook_profiler(main, enabled):
    import ctypes
    import _infinilm
    api = ctypes.CDLL(_infinilm.__file__, mode=os.RTLD_NOW | os.RTLD_NOLOAD)
    count = api.h3_refiner_count
    count.argtypes, count.restype = [ctypes.c_int] * 2, ctypes.c_int
    original = main.install_component_profilers
    def install(report, **components):
        profiler = original(report, **components)
        runner = components["transformer"].runner
        measure = report.measure
        @contextmanager
        def measure_request(name, *, synchronize=False):
            if name != "generation.pipeline_total":
                with measure(name, synchronize=synchronize):
                    yield
                return
            request = Request(runner) if enabled else None
            token = REQUEST.set(request)
            try:
                with measure(name, synchronize=synchronize):
                    yield
            finally:
                REQUEST.reset(token)
                if request is not None:
                    request.release()
                report.measure = measure
                print("H3_TEXT_REFINER", json.dumps(dict(enabled=enabled,
                      computed=[count(i,0) for i in range(8)], reused=[count(i,1) for i in range(8)])), flush=True)
        report.measure = measure_request
        return profiler
    main.install_component_profilers = install


def rewrite(path, old, new):
    src = path.read_text()
    if src.count(old) != 1:
        raise ValueError(f"Unexpected source in {path}: {old}")
    src = src.replace(old, new)
    compile(src, str(path), "exec")
    path.write_bytes(src.encode())


def artifacts():
    archive = Path(__file__).with_name("refiner-qkv.zip")
    if not archive.is_file():
        archive = Path(os.environ["IFAB_AFS_HOME"]) / "h3-qkv-column-load/refiner-qkv.zip"
    with zipfile.ZipFile(archive) as bundle:
        meta = json.loads(bundle.read("build.json"))
    if meta["scope"] != "sequence_parallel" or meta["sha256"] != REFINER_BINARY:
        raise ValueError("Unexpected text-refiner extension")
    return archive, meta["sha256"]


def install(tree, base_install, enabled, case):
    import run_column_blas
    from run_column_qkv import install as install_qkv
    from run_resident_graph import install as install_graph
    if case == "historical":
        import run_historical_qkv as adapter
    else:
        adapter = run_column_blas
    archive, expected = artifacts()
    install_qkv(tree, base_install, arm="B", archive_name=str(archive), expected_binary=expected,
                blas_script=Path(adapter.__file__).resolve(), native_entry_only=True,
                decoder_install=partial(install_graph, replay=True, from_request=True))
    folder = tree / "attention-identity-default-v1/python/infinilm"
    helper = folder / "multimodal/_h3_refiner_cache.py"
    if helper.exists() or helper.is_symlink():
        raise ValueError("Unexpected request cache module")
    shutil.copyfile(__file__, helper)
    runner = folder / "multimodal/minimax_h3.py"
    site = "        output = self.engine.forward_raw(None, **native_inputs)"
    rewrite(runner, site, "        from ._h3_refiner_cache import forward\n"
                         "        output = forward(self, inputs.encoder_hidden_states, native_inputs)")
    engine = folder / "infer_engine.py"
    src = engine.read_text()
    begin, end = src.index("    def forward_raw("), src.index("    def generate(", src.index("    def forward_raw("))
    original = body = src[begin:end]
    for old,new in [
        ("        top_p=None,\n", "        top_p=None,\n        h3_refiner_slots=None,\n        h3_refiner_ready=False,\n"),
        ("            output = super().forward(\n                self._build_input(", "            native_input = self._build_input("),
        ("                )\n            )\n            return {", """                )
            if h3_refiner_slots is not None:
                native_input.h3_refiner_slots = h3_refiner_slots
                native_input.h3_refiner_ready = h3_refiner_ready
            output = super().forward(native_input)
            return {""")]:
        if body.count(old) != 1:
            raise ValueError(f"Unexpected raw native engine API near {old!r}")
        body = body.replace(old,new)
    rewrite(engine, original, body)
    # This private engine receives all checkpoint updates via these methods.
    # A revision change invalidates even when the same Python engine is reused.
    load = "    def load_state_dict(self, state_dict, strict=None):"
    rewrite(engine, load, """    _h3_weight_revision = 0

    def load_param(self, *args, **kwargs):
        self._h3_weight_revision += 1
        return super().load_param(*args, **kwargs)

    def load_params(self, *args, **kwargs):
        self._h3_weight_revision += 1
        return super().load_params(*args, **kwargs)

""" + load + "\n        self._h3_weight_revision += 1")
    finalize = "    def process_weights_after_loading(self):"
    rewrite(engine, finalize, finalize + "\n        self._h3_weight_revision += 1")
    policy = folder / "multimodal/_h3_decoder_residency.py"
    anchor = '    print("H3_VAE_POLICY per-rank-admission", flush=True)'
    rewrite(policy, anchor, "    import __main__\n    from ._h3_refiner_cache import hook_profiler\n"
                          f"    hook_profiler(__main__, {enabled!r})\n" + anchor)


def coverage(log, arm, case):
    from run_graph_reference import graph_coverage
    def marker(name):
        line, = re.findall(r"^"+name+r" (.+)$", log, re.M)
        return json.loads(line)
    pod = case == "pod"
    calls = 9 if pod else 49
    refiner, qkv, blas, steps = [marker(n) for n in ("H3_TEXT_REFINER","H3_COLUMN_QKV","H3_COLUMN_BLAS","H3_COLUMN_STEPS")]
    expected = 50*calls
    if (qkv["binary_sha256"] != REFINER_BINARY or qkv["constructed"] != [50]*8 or qkv["uploads_checked"] != 8 or
            qkv["pod_calls"] != [expected if pod else 0]*8 or qkv["all_calls"] != [expected+50]*8 or
            blas["hits"] != [expected]*8 or blas["extra_weight_copies"] != [0]*8 or len(steps) != calls or
            refiner["enabled"] != (arm=="B") or refiner["computed"] != [int(arm=="B")]*8 or
            refiner["reused"] != [calls-1 if arm=="B" else 0]*8):
        raise ValueError(f"Incomplete native coverage: {refiner}, {qkv}, {blas}")
    return dict(refiner=refiner, qkv=qkv, blas=blas, dit_seconds=steps,
                vae=graph_coverage(log,[7]*6+[0,0] if pod else [14]*8))


REFINER_BINARY = "4cbaf5dffde7f2237817bff7a5871fe70c7955a559becd06d77d05aed7c074dc"

if __name__ == "__main__":
    import argparse
    import hashlib
    import runpy
    case_parser = argparse.ArgumentParser(add_help=False)
    case_parser.add_argument("--case", choices=("pod","historical"), default="pod")
    options, rest = case_parser.parse_known_args()
    sys.argv[1:] = rest
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    sys.path[1:1] = [str(afs / name) for name in (
        "h3-fl2va-sequence-release", "h3-sequence-graph", "h3-resident-graph-native", "h3-historical-qkv-blas")]
    runner = afs / "h3-historical-qkv-blas/run_tile_streams.py"
    if hashlib.sha256(runner.read_bytes()).hexdigest() != "5490dbf1c6986d34a48f3fe12a394dd2bd712e0f0353d9da9a4125371efb6f14":
        raise ValueError("Unexpected two-profile comparison runner")
    main = runpy.run_path(str(runner))["main"]
    main(partial(install, enabled=True, case=options.case), partial(coverage, case=options.case),
         control_install=partial(install, enabled=False, case=options.case), case=options.case)
