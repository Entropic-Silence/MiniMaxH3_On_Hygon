"""Run complete POD requests with production or packed QKV and score their decoded videos."""
import argparse
from contextlib import ExitStack
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import sys
import tempfile
from unittest.mock import patch
import zipfile


HERE = Path(__file__).resolve().parent
PLUGIN = "9d4e6fa8cec14163d5d092d9c71729125b8b375a40d4a55b68cb9b068bf183da"
REFERENCE = "b8a9d9ff1fb55e36dd97f3978ec785c83d8cb4443d35d81fdeb53a63fb22fd55"
CORE = "e989c17f649643da1b0568f7c406c9ea8c46e06c9815d711b3f08e82b300575b"
INFOP = "71dab702c4d1b2dd0c9611500c668bf1e38dd5445531e9fdb4c74945263af0d3"
PACK_BYTES = 21504 * 5376 * 2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_plugin(restored, payload):
    flags = os.RTLD_NOW | os.RTLD_GLOBAL | os.RTLD_NOLOAD
    for name, expected in (("attention-identity-default-v1/lib/libinfinicore_cpp_api.so", CORE),
                           ("gemm-lengths-v1/lib/libinfiniop.so", INFOP)):
        path = restored / name
        if digest(path) != expected:
            raise ValueError(f"Unexpected release library: {name}")
        ctypes.CDLL(str(path), mode=flags)
    path = payload / "libh3_qkv_layout.so"
    if digest(path) != PLUGIN:
        raise ValueError("Unexpected QKV adapter")
    lib = ctypes.CDLL(str(path), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    for fn, argc in (("prepare_qkv", 1), ("start_qkv", 1), ("qkv_count", 2),
                     ("finish_qkv", 0), ("release_qkv_rank", 1)):
        getattr(lib, fn).argtypes = [ctypes.c_int] * argc
        getattr(lib, fn).restype = ctypes.c_int
    return lib


def checked(fn, *args):
    status = fn(*args)
    if status != 0:
        raise RuntimeError(f"{fn.__name__}{args} returned {status}")


def run_entry(entry, restored, payload, arm, observation):
    import infinicore
    import torch
    cli = runpy.run_path(str(entry))["main"]
    if torch.cuda.device_count() != 8 or any(
            torch.cuda.get_device_properties(i).gcnArchName.split(":")[0] != "gfx936" for i in range(8)):
        raise RuntimeError("Eight BW1000 GPUs required")
    install = cli.__globals__["install_component_profilers"]
    previous = infinicore.device._from_infinicore_device(infinicore.get_device())
    report = {}
    measured = None
    active = False
    prepared = []
    calls = 0
    lib = None

    def select(rank):
        infinicore.set_device(infinicore.device("cuda", rank))

    def finish():
        nonlocal active
        if active:
            for rank in range(8):
                torch.cuda.synchronize(rank)
            report["hits"] = [lib.qkv_count(i, 0) for i in range(8)]
            report["packed_weights"] = [lib.qkv_count(i, 1) for i in range(8)]
            checked(lib.finish_qkv)
            active = False
        if prepared:
            try:
                for rank in prepared:
                    select(rank)
                    checked(lib.release_qkv_rank, rank)
                prepared.clear()
            finally:
                infinicore.set_device(previous)

    def before(module, inputs):
        nonlocal calls, active
        calls += 1
        if calls == 1:
            free = [torch.cuda.mem_get_info(i)[0] for i in range(8)]
            report["free_before_formal_dit"] = free
            if arm == "B":
                # Spare capacity for the unmodified attention/collective workspaces.
                cap = min(50, max(0, (min(free) - (7 << 30)) // PACK_BYTES))
                if not cap:
                    raise RuntimeError(f"Insufficient memory to pack one projection: {free}")
                checked(lib.start_qkv, cap)
                active = True
                report["weight_limit"] = cap
                print("H3_QKV_PACK_LIMIT", cap, free, flush=True)

    def after(module, inputs, result):
        if calls == 9 and active:
            finish()

    try:
        if arm == "B":
            lib = load_plugin(restored, payload)
            try:
                with patch.dict(os.environ, INFINICORE_HYGON_GEMM="blas", H3_BW_GEMM_SELECTIVE="0"):
                    for rank in range(8):
                        select(rank)
                        prepared.append(rank)
                        checked(lib.prepare_qkv, rank)
            finally:
                infinicore.set_device(previous)
        with ExitStack() as scope:
            def profile(timing, **kwargs):
                nonlocal measured
                measured = timing
                module = kwargs["transformer"]
                scope.callback(module.register_forward_pre_hook(before).remove)
                scope.callback(module.register_forward_hook(after).remove)
                return install(timing, **kwargs)
            scope.enter_context(patch.dict(cli.__globals__, install_component_profilers=profile))
            cli()
        steps = measured.values["compute.h3_transformer"]
        if calls != 9 or len(steps) != 9 or min(steps) <= 0:
            raise ValueError("Incomplete formal DiT timings")
        if arm == "B" and (min(report["packed_weights"]) <= 0 or
                            report["hits"] != [n * 9 for n in report["packed_weights"]]):
            raise ValueError(f"Unexpected projection coverage: {report}")
        movie = Path(sys.argv[sys.argv.index("--output") + 1])
        reference = payload / "reference.mp4"
        if digest(reference) != REFERENCE:
            raise ValueError("Unexpected reference video")
        compare = runpy.run_path(str(entry.with_name("minimax_h3_compare.py")))["compare_video_streams"]
        score = compare(reference, movie)
        if (not score["metadata_size_match"] or not score["decoded_length_match"] or score["shape_mismatches"]
                or (score["left_frames"], score["right_frames"]) != (124, 124) or score["ssim_match_percent"] is None):
            raise ValueError("Incomplete POD comparison")
        report.update(arm=arm, formal_dit_seconds=steps, official=score, output_sha256=digest(movie))
        save(observation, report)
    finally:
        finish()


def request(replay, native, model, restored, work, payload, folder, team, arm):
    folder.mkdir()
    observation = folder / "observation.json"
    base = replay.platform_script
    def launch(temp, entry, tree, env):
        script = base(temp, entry, tree, env)
        if entry.name == "minimax_h3.py":
            old = f"    runpy.run_path({str(entry)!r}, run_name='__main__')"
            body = script.read_text()
            if body.count(old) != 1:
                raise RuntimeError("Unexpected formal generation launcher")
            replacement = (f"    from pathlib import Path\n    runpy.run_path({str(Path(__file__).resolve())!r})"
                           f"['run_entry'](Path({str(entry)!r}), Path({str(tree)!r}), Path({str(payload)!r}),"
                           f" {arm!r}, Path({str(observation)!r}))")
            script.write_text(body.replace(old, replacement))
        return script
    argv = [replay.__file__, "pod", "native", "--platform-runtime", "--team", team, "--model", str(model),
            "--restored", str(restored), "--image", str(restored / "assets/first_frame.png"), "--output", str(folder)]
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        with patch.object(replay, "platform_script", launch), patch.object(sys, "argv", argv):
            replay.main(Path(tmp))
    movie_dir, = folder.glob("pod-native-*")
    row = json.loads(observation.read_bytes())
    row["native"] = native.verify_native(movie_dir, replay.profile("pod"))
    if row["native"]["sha256"] != row["output_sha256"]:
        raise ValueError("Compared and decoded videos differ")
    row["seconds"] = {k: float(v) for k, v in re.findall(r"^\s*([\w.]+)\s+(\d+\.\d+) s(?:\s|$)",
                      (movie_dir / "generation.log").read_text(errors="replace"), re.M)}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", default="Entropic", choices=("Entropic", "ljy060802"))
    parser.add_argument("--order", default="AB", choices=("AB", "BA"))
    args = parser.parse_args()
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    out = Path(os.environ["IFAB_OUTPUT_DIR"]).resolve(strict=True)
    sys.path.insert(0, str(afs / "h3-native-release"))
    import run_native as native
    import replay_puppy as replay
    from restore_from_afs import restore_from_afs
    from run_historical_from_afs import readable_model
    work = None
    report = dict(stage="restoring", profile=replay.profile("pod"), order=args.order, runs=[])
    receipt = out / "result.json"
    save(receipt, report)
    try:
        if digest(Path(replay.__file__)) != native.REPLAY:
            raise ValueError("Unexpected scheduler replay")
        model = readable_model(None, afs)
        assets = restore_from_afs(platform_runtime=True)
        restored, work = Path(assets["restored_root"]).resolve(), Path(assets["work"])
        native.install(restored)
        payload = work / "qkv-payload"
        payload.mkdir()
        with zipfile.ZipFile(HERE / "qkv-layout.zip") as package:
            for name, expected in (("libh3_qkv_layout.so", PLUGIN), ("reference.mp4", REFERENCE)):
                data = package.read(name)
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"Unexpected {name}")
                (payload / name).write_bytes(data)
        for i, arm in enumerate(args.order, 1):
            report["stage"] = f"{i}-{arm}"
            save(receipt, report)
            row = request(replay, native, model, restored, work, payload, out / report["stage"], args.team, arm)
            report["runs"].append(row)
            save(receipt, report)
        report["stage"] = "complete"
    except Exception as error:
        report.update(stage="failed", error=str(error))
        raise
    finally:
        save(receipt, report)
        if work is not None:
            shutil.rmtree(work)


if __name__ == "__main__":
    main()
