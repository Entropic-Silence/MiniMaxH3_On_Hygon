"""Run native POD ABBA after the official identical-input Welford screen passes."""
import ctypes as C
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import sys

HERE = Path(__file__).resolve().parent
SCREEN_JOB = "39f0797c1a1a495d9af98660b1bfbbc4"
KERNELS = {1152: "bdd3b69f1647cd74c48fb822e2003cf89ae2b6a4f1ebee57b4c4254759c98416",
           4608: "cf0f58724ea5624246d303cddea0b07d75cd843712d2672fa56156493cd91337"}
BRIDGE = "357e44f2d719a232437747d0154a767b3b24725f3ed6d6fb09d7cb4f72fed6e4"
CORE = "e989c17f649643da1b0568f7c406c9ea8c46e06c9815d711b3f08e82b300575b"
MAPPED = "c1c40350a7b13405bfb2321602964fd14d21b2bb43b0ee03ae891d354be4bcee"
COMBINED = "bcf8a27e2f93e245c84ff0ce725d854dde633ec7363b55657cf2e55d246783d4"
HARNESS = "5490dbf1c6986d34a48f3fe12a394dd2bd712e0f0353d9da9a4125371efb6f14"
NATIVE = "4f64c689108eb9c588c8cb38538a92723e55f8499d776dbb1213bc803ced4d5a"
RESIDENT = "7a16c9287a190e7032050a72508296306ad03ab106138f7b4a05d82d298a3a08"
CLI = "f48fa5bb7cffd3adecd68984e4c27f6547708e4a04cd79bd6697c9bb70c4e8dc"
IMAGE = "c053d4ac8eeb7cf2e96c775b6d073a4f51e5bc64af6a8946be664c876c277427"
NAMES = tuple([f"blocks.{i}.norm{j}" for i in range(27) for j in (1, 2)] +
              ["merger.norm"] + [f"deepstack_merger_list.{i}.norm" for i in range(3)])
PARAM = re.compile(r"(?:.*\.)?visual\.(.+)\.(weight|bias)")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path, expected):
    path = Path(path).resolve(strict=True)
    if sha(path) != expected:
        raise ValueError(f"Unexpected {path}")
    return path


def canonical(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def screen_gate(path):
    raw = path.read_bytes()
    top = json.loads(raw)
    a = top["audit"]
    rows = a["same_input"]
    if (top["stage"] != "complete" or top["diagnostic_only"] is not True or set(rows) != set(NAMES)
            or canonical([a["profile"], a["inputs"], a["condition_sha256"]]) !=
            "63ad625523ee819813683087e9335fb7a7df299648cd6469e4ce2adae41ceef4"
            or canonical({name: r["released"] for name, r in rows.items()}) !=
            "93a5746827852512f769d3803732a8c8540093c843e4d9826ade413e20932696"
            or a["library_sha256"] != {str(k): v for k, v in KERNELS.items()}
            or a["counts"] != {"released": dict(elements=57729024, different=1931),
                               "ninetoothed_welford": dict(elements=57729024, different=0)}):
        raise ValueError("Official 58-site LayerNorm screen is incomplete or did not reach bit parity")
    for name in NAMES:
        row = rows[name]["ninetoothed_welford"]
        if row != dict(shape=rows[name]["released"]["shape"], elements=995328, different=0,
                       max_abs=0.0, relative_l2=0.0):
            raise ValueError(f"LayerNorm screen parity failed at {name}")
    return hashlib.sha256(raw).hexdigest()


def bindings(state, dtype):
    if len(state) != 8:
        raise ValueError("Expected eight native Qwen rank states")
    weights, biases = [], []
    for rank, entries in enumerate(state):
        values = {}
        for key, value in entries.items():
            m = PARAM.fullmatch(key)
            if not m or m[1] not in NAMES:
                continue
            site = (m[1], m[2])
            width = 4608 if m[1].startswith("deepstack_merger_list.") else 1152
            if (site in values or value.device.index != rank or value.dtype != dtype or
                    tuple(value.shape) != (width,) or not value.is_contiguous() or not value.data_ptr()):
                raise ValueError(f"Wrong native parameter on rank {rank}: {key}")
            values[site] = value.data_ptr()
        if len(values) != 2 * len(NAMES):
            raise ValueError(f"Missing visual LayerNorm parameters on rank {rank}")
        weights.extend(values[name, "weight"] for name in NAMES)
        biases.extend(values[name, "bias"] for name in NAMES)
    if len(set(weights + biases)) != 928:
        raise ValueError("Aliased visual LayerNorm parameters")
    return weights, biases


def native_forward(engine, ids, inputs, project, enabled, screen_sha):
    from infinilm.multimodal._h3_refiner_cache import REQUEST
    if REQUEST.get() is None:
        return engine.forward_raw(ids, **inputs)
    import infinicore
    project = Path(project)
    core = checked(Path(__file__).resolve().parents[3] / "lib/libinfinicore_cpp_api.so", CORE)
    runtime = C.CDLL(str(core), mode=os.RTLD_NOW | os.RTLD_NOLOAD | os.RTLD_GLOBAL)
    bridge = C.CDLL(str(checked(project / "libh3_welford_dispatch.so", BRIDGE)), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    ptr = C.c_void_p
    for name, args in (("norm_start", [C.POINTER(ptr)]*2 + [ptr]*3), ("norm_count", [C.c_uint]*2), ("norm_finish", [])):
        fn = getattr(bridge, name)
        fn.argtypes, fn.restype = args, C.c_int
    libs = []
    ops = []
    for width, digest in KERNELS.items():
        name = f"h3_vision_welford_{width}"
        lib = C.CDLL(str(checked(project / (name + ".so"), digest)), mode=os.RTLD_NOW | os.RTLD_LOCAL)
        libs.append(lib)
        ops.append(C.cast(getattr(lib, "launch_" + name), ptr) if enabled else None)
    # Keep the engine-owned tensor references and module handles live through all worker submissions.
    state = engine.state_dict()
    weights, biases = bindings(state, infinicore.bfloat16._underlying)
    previous = infinicore.device._from_infinicore_device(infinicore.get_device())
    try:
        infinicore.set_device(infinicore.device("cuda", 0))
        rc = bridge.norm_start((ptr*464)(*weights), (ptr*464)(*biases), C.cast(libs[0].hipGetDevice, ptr), *ops)
    finally:
        infinicore.set_device(previous)
    if rc:
        raise RuntimeError(f"Visual LayerNorm dispatch setup returned {rc}")
    try:
        result = engine.forward_raw(ids, **inputs)
        calls = [[bridge.norm_count(r, i) for i in range(len(NAMES))] for r in range(8)]
    finally:
        try:
            for r in range(8):
                infinicore.set_device(infinicore.device("cuda", r))
                infinicore.sync_device()
        finally:
            try:
                if bridge.norm_finish():
                    raise RuntimeError("Failed to restore native LayerNorm")
            finally:
                infinicore.set_device(previous)
    argv = sys.argv.copy()
    print("H3_VISION_WELFORD", json.dumps(dict(enabled=enabled, calls=calls, kernels=KERNELS, bridge=BRIDGE,
          core=CORE, runner=sha(__file__), screen=screen_sha, argv=argv, cli=sha(argv[0]),
          image=sha(argv[argv.index("--first-frame")+1]))), flush=True)
    return result


def install(tree, base, enabled, screen_sha):
    import run_combined_blocks
    import run_mapped_dit
    checked(run_mapped_dit.__file__, MAPPED)
    checked(run_combined_blocks.__file__, COMBINED)
    run_mapped_dit.install(tree, base, enabled=True, case="pod")
    folder = tree / "attention-identity-default-v1/python/infinilm/multimodal"
    cli = folder / "minimax_h3.py"
    helper = folder / "_h3_welford_trial.py"
    anchor = "            output = self.engine.forward_raw(input_ids, **native_inputs)"
    text = cli.read_text()
    if text.count(anchor) != 1 or helper.exists() or helper.is_symlink():
        raise ValueError("Expected the unique native Qwen encode entry in a fresh restored tree")
    source = text.replace(anchor, "            from ._h3_welford_trial import native_forward\n"
                          f"            output = native_forward(self.engine, input_ids, native_inputs, {str(HERE)!r}, "
                          f"{enabled!r}, {screen_sha!r})")
    compile(source, str(cli), "exec")
    shutil.copyfile(__file__, helper)
    cli.write_bytes(source.encode())


def coverage(log, arm, screen_sha):
    import run_mapped_dit
    checked(run_mapped_dit.__file__, MAPPED)
    # The released progress meter can end immediately before the first residency JSON record.
    normalized = re.sub(r"(Loading checkpoint shards: *\d+%\|[^\r\n]*?\[[^\r\n\]]+\])"
                        r"(?=\[h3\.residency\] \{)", r"\1\n", log)
    base = run_mapped_dit.coverage(normalized, "B", "pod")
    receipt, = map(json.loads, re.findall(r"^H3_VISION_WELFORD (.+)$", log, re.M))
    argv = receipt["argv"]
    flags = ("--model-path", "--text", "--first-frame", "--gpus", "--steps", "--seed", "--num-frames",
             "--width", "--height", "--output")
    if (len(argv) != 22 or argv[1] != "fl2va" or argv[2::2] != list(flags)
            or Path(argv[0]).parts[-2:] != ("resident", "minimax_h3.py") or receipt["cli"] != CLI
            or Path(argv[3]).name != "MiniMax-H3" or argv[5] != "A dog falls asleep"
            or Path(argv[7]).name != "first_frame.png" or argv[9:20:2] != ["0,1,2,3,4,5,6,7","10","42","124","576","384"]
            or Path(argv[-1]).name != "output.mp4" or not Path(argv[-1]).parent.name.startswith("pod-native-")
            or re.findall(r"^\[done\] Saved to: (.+)$", log, re.M) != [argv[-1]]
            or receipt["image"] != IMAGE or receipt["enabled"] is not (arm == "B")
            or receipt["kernels"] != {str(k):v for k,v in KERNELS.items()} or receipt["bridge"] != BRIDGE
            or receipt["screen"] != screen_sha or receipt["core"] != CORE or receipt["runner"] != sha(__file__)
            or receipt["calls"] != [[1]*58 for _ in range(8)]):
        raise ValueError("Unexpected native POD visual LayerNorm receipt")
    return dict(**base, visual_layer_norm=receipt)


def main():
    if sys.argv[1:] not in ([], ["--order", "ABBA"]):
        raise ValueError("The native Welford comparison requires POD ABBA")
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    screen_sha = screen_gate(afs / "outputs" / SCREEN_JOB / "result.json")
    sys.path[1:1] = [str(afs/n) for n in ("h3-fl2va-sequence-release", "h3-historical-qkv-blas", "h3-sequence-graph",
        "h3-resident-graph-native", "h3-graph-setup-schedule", "h3-dit-shard-prefetch", "h3-bw-dense-and-loading-dec01")]
    reader = afs / "h3-mapped-reader"
    checked(reader/"run_native.py", NATIVE)
    checked(reader/"resident_release.py", RESIDENT)
    harness = checked(afs / "h3-historical-qkv-blas/run_tile_streams.py", HARNESS)
    runpy.run_path(str(harness))["main"](partial(install, enabled=True, screen_sha=screen_sha),
        partial(coverage, screen_sha=screen_sha), control_install=partial(install, enabled=False, screen_sha=screen_sha),
        case="pod")


if __name__ == "__main__":
    main()
