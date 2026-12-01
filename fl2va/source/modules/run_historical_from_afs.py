"""Run the puppy case on eight cards using the sealed preliminary implementation.

The default historical case uses 768x768 and 50 steps. The POD guide case uses
576x384 and 10 steps. Each invocation creates its own output directory.
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from restore_from_afs import PARTS, check_zip, private_upload_dir, restore_from_afs, scratch_directory

# Project uploads place the three scripts side by side. The local sources keep
# the existing replay entry one directory above the transfer helpers.
if not Path(__file__).with_name("replay_puppy.py").is_file():
    sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
import replay_puppy as replay


def readable_model(requested, afs):
    if requested:
        candidates = [requested]
    else:
        candidates = []
        shared = os.environ.get("IFAB_SHARED_MODELS")
        if shared and Path(shared).is_absolute():
            # The scheduler can publish either a checkpoint or its shared parent.
            # Try explicit H3 locations without listing sibling models or accounts.
            base = Path(shared)
            candidates.extend((base, base / "MiniMax-H3", base / "MiniMaxAI/MiniMax-H3"))
        candidates.extend((Path("/public/home/aclsylqidf/shared/MiniMax-H3"), afs / "MiniMax-H3",
                           afs / "files/MiniMax-H3", Path("/root/private_data/shared/MiniMax-H3")))
    problems = []
    for path in dict.fromkeys(candidates):
        try:
            identity = replay.checkpoint(path)
            if not identity:
                raise ValueError("index hashes, shard counts or byte totals differ")
            modular = path / "diffusers" if (path / "diffusers").is_dir() else path
            for component in identity["component_counts_and_bytes"]:
                for shard in (modular / component).glob("*.safetensors"):
                    with shard.open("rb") as stream:
                        if not stream.read(1):
                            raise ValueError(f"empty shard {shard.name}")
            return path.resolve()
        except (OSError, ValueError) as exc:
            problems.append(f"{path}: {type(exc).__name__}: {exc}")
    raise RuntimeError("The original checkpoint is unavailable: " + " | ".join(problems))


def probe_gpu(python, env, origin=""):
    probe = """import json, pathlib, sys, torch
count = torch.cuda.device_count()
arches = [torch.cuda.get_device_properties(i).gcnArchName.split(':')[0] for i in range(count)]
actual = dict(torch=str(torch.__version__), hip=torch.version.hip, arches=arches,
              module=str(pathlib.Path(torch.__file__).resolve()), python=sys.executable, n=count)
if not (sys.version_info[:2] == (3, 11) and actual['torch'] == '2.9.0' and
        actual['hip'] == '6.3.26093' and arches == ['gfx936'] * 8 and
        (not sys.argv[1] or pathlib.Path(actual['module']) == pathlib.Path(sys.argv[1]).resolve())):
    raise RuntimeError('unsupported eight-card backend: ' + json.dumps(actual))
for i in range(count):
    if (torch.ones(1, device=f'cuda:{i}', dtype=torch.bfloat16) + 1).item() != 2:
        raise RuntimeError(f'BF16 arithmetic failed on device {i}')
print(json.dumps(actual), flush=True)
"""
    ran = subprocess.run([str(python), "-B", "-c", probe, origin],
                         env=env, text=True, capture_output=True, timeout=120)
    if ran.returncode:
        raise RuntimeError((ran.stdout + ran.stderr).strip()[-2000:] or f"GPU preflight exit {ran.returncode}")
    return json.loads(ran.stdout.splitlines()[-1])


def check_gpu(afs):
    receipt = afs / "h3-runtime-20261126/runtime.json"
    saved = replay.bootstrap(receipt) if receipt.is_file() else None
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if saved:
        env.update(saved[0]["environment"])
    else:
        # For a fresh official image, discover torch from its interpreter and DTK.
        env.pop("PYTHONPATH", None)
    activated = subprocess.check_output(
        ["bash", "-c", 'set -e; source /opt/dtk/env.sh >&2; env -0'], env=env, timeout=30)
    env = dict(line.decode().split("=", 1) for line in activated.split(b"\0") if line)
    if saved:
        record, details = saved
        replay.apply_bootstrap_paths(env, record, details)
        return probe_gpu(record["python"], env, details["module"])

    paths = [shutil.which("python3.11", path=env.get("PATH")), "/usr/local/bin/python3",
             shutil.which("python3", path=env.get("PATH")), sys.executable]
    errors = []
    for python in dict.fromkeys(p for p in paths if p and Path(p).is_file()):
        try:
            result = probe_gpu(python, env)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            errors.append(f"{python}: {exc}")
            continue
        # Save the installer's receipt format after the strict live probe has passed.
        record = dict(python=result["python"], validated="HIP gfx936, eight distinct ordinals and BF16 device operations",
                      environment={k:env[k] for k in ("PYTHONPATH","LD_LIBRARY_PATH") if k in env},
                      details=json.dumps(result))
        receipt.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=receipt.parent, suffix=".tmp", delete=False) as tmp:
            tmp.write((json.dumps(record, indent=2) + "\n").encode("utf-8"))
        tmp_path = Path(tmp.name)
        try:
            replay.bootstrap(tmp_path)
            if receipt.is_file():
                # A concurrent job or installer may have published its own receipt.
                record, details = replay.bootstrap(receipt)
                replay.apply_bootstrap_paths(env, record, details)
                return probe_gpu(record["python"], env, details["module"])
            tmp_path.replace(receipt)
        finally:
            tmp_path.unlink(missing_ok=True)
        print("FIRST_STAGE validated the preinstalled eight-card runtime", flush=True)
        return result
    raise RuntimeError("No compatible preinstalled eight-card runtime found: " + " | ".join(errors))


def check_only(afs, output, requested, *, probe_platform=False):
    report = dict(check_only=True, inference_run=False, gpu_checked=False, stage="checking-inputs",
                  model={}, dtk={}, transfers={})
    dest = output / "first-stage-check.json"
    replay.save(dest, report)
    try:
        model = readable_model(requested, afs)
        report["model"] = {"readable": True, "path": str(model)}
    except (OSError, ValueError, RuntimeError) as exc:
        report["model"] = {"readable": False, "error": str(exc)}
    replay.save(dest, report)
    dtk = Path("/opt/dtk/env.sh")
    try:
        with dtk.open("rb") as stream:
            report["dtk"] = {"readable": bool(stream.read(1)), "path": str(dtk)}
    except OSError as exc:
        report["dtk"] = {"readable": False, "path": str(dtk), "error": str(exc)}
    replay.save(dest, report)
    try:
        folder = private_upload_dir(allow_incomplete=True)
        report["source"] = str(folder)
        for name, size, expected in PARTS:
            report["stage"] = "checking " + name
            replay.save(dest, report)
            try:
                report["transfers"][name] = check_zip(folder, name, size, expected)
            except (OSError, ValueError) as exc:
                report["transfers"][name] = {"matched": False, "error": str(exc)}
            replay.save(dest, report)
    except OSError as exc:
        report["source_error"] = str(exc)
    results = report["transfers"].values()
    report["transfers_verified"] = len(results) == len(PARTS) and all(v["matched"] for v in results)
    report["inputs_ready"] = report["transfers_verified"] and report["model"]["readable"] and report["dtk"]["readable"]
    if probe_platform:
        report.update(stage="checking-platform-torch")
        replay.save(dest, report)
        runtime = replay.platform_runtime()
        report["platform_runtime"] = runtime
        report["inputs_ready"] = (report["transfers_verified"] and report["model"]["readable"]
                                  and runtime["passed"])
        report["gpu_checked"] = True
    report["stage"] = "checked"
    replay.save(dest, report)
    print(json.dumps(report), flush=True)
    return report["inputs_ready"] and (not probe_platform or runtime["passed"])


def paired_summary(runs, profile):
    # The original generator writes these component timers only to stdout.
    metrics = ("generation.pipeline_total", "total.end_to_end")
    timings = {}
    for mode in ("native", "reference"):
        directory = runs[mode]
        media = json.loads((directory / "media.json").read_text(encoding="utf-8"))
        if (media.get("passed") is not True or media.get("errors") != [] or
                any(media.get(k) != profile[k] for k in ("width", "height", "frames", "fps")) or
                not (abs(media["duration_seconds"] - profile["duration_seconds"]) <= 1 / profile["fps"]) or
                (profile["audio_required"] and not media["audio_samples"] > 0)):
            raise ValueError(f"{mode} decoded media differs from {profile['case']}")
        log = (directory / "generation.log").read_text(encoding="utf-8", errors="replace")
        sections = log.split("[timing] MiniMax-H3 profile")
        if len(sections) != 2:
            raise ValueError(f"{mode} generation.log requires one completed timing report")
        values = {}
        for metric in metrics:
            lines = re.findall(r"^  " + re.escape(metric) + r"[ \t]+(.*)$", sections[1], re.MULTILINE)
            if len(lines) != 1 or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?[ \t]+s", lines[0].strip()):
                raise ValueError(f"{mode} missing or invalid {metric} in generation.log")
            value = float(lines[0].split()[0])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{mode} requires positive finite {metric}")
            values[metric] = value
        if values["total.end_to_end"] < values["generation.pipeline_total"]:
            raise ValueError(f"{mode} end-to-end timer is shorter than its pipeline timer")
        timings[mode] = values

    # With pre-generated inputs, the pinned comparator's final FL2VA report is
    # printed to stdout. Compare dimensions and decoded counts to the requested
    # profile too: two identically wrong videos can pass its equality checks.
    compare_log = (runs["compare"] / "comparison.log").read_text(encoding="utf-8", errors="replace")
    reports = compare_log.split("[result] MiniMax-H3 video comparison")
    size = f"{profile['width']}x{profile['height']}"
    frames = profile["frames"]
    pattern = (rf"FL2VA\s+Size:[ \t]+PASS \(PyTorch {size}, InfiniLM {size}\)\s+"
               rf"Length:[ \t]+PASS \(PyTorch {frames} frames, InfiniLM {frames} frames\)\s+"
               r"Average SSIM:[ \t]+([0-9]+\.[0-9]{3})%")
    match = re.fullmatch(pattern, reports[1].strip()) if len(reports) == 2 else None
    if not match:
        raise ValueError(f"missing or invalid official FL2VA comparison for {profile['case']}")
    ssim = float(match.group(1))
    if not math.isfinite(ssim) or not 0 <= ssim <= 100:
        raise ValueError(f"official FL2VA SSIM outside 0..100: {ssim}")
    ratios = {k: timings["reference"][k] / timings["native"][k] for k in metrics}
    if not all(math.isfinite(v) and v > 0 for v in ratios.values()):
        raise ValueError("invalid FL2VA speedup ratio")
    return dict(timings_seconds=timings, speedup_reference_over_native=ratios,
                official_fl2va=dict(width=profile["width"], height=profile["height"], decoded_frames=frames,
                                    size_passed=True, length_passed=True, ssim_match_percent=ssim))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="verify uploaded bytes and model/DTK access without restoring or probing GPUs")
    parser.add_argument("--check-platform", action="store_true", help="also test the already configured Python and BF16 on each visible device, without running inference")
    parser.add_argument("--platform-runtime", action="store_true", help="run the sealed implementation with the platform's preconfigured python3 and HIP environment")
    parser.add_argument("--image-libraries", action="store_true",
                        help="use the SSH image's DTK libraries and current vendor interpreter")
    parser.add_argument("--case", choices=("historical", "pod"), default="historical")
    parser.add_argument("--team", choices=("Entropic", "ljy060802"), default="ljy060802")
    parser.add_argument("--model", type=Path, default=os.environ.get("H3_MODEL"))
    parser.add_argument("--work-parent", type=Path, help="existing writable directory on a node-local filesystem")
    parser.add_argument("--mode", choices=("native", "reference", "pair"), default="native",
                        help="pair runs native and reference plus the historical comparator in this job")
    args = parser.parse_args()
    args.platform_runtime = args.platform_runtime or args.image_libraries
    afs_name = os.environ.get("IFAB_AFS_HOME")
    output_name = os.environ.get("IFAB_OUTPUT_DIR")
    output = Path(output_name).resolve() if output_name else None
    if not afs_name and output is not None and output.parent.name == "outputs":
        afs_name = str(output.parent.parent)
    if not afs_name:
        raise ValueError("The platform did not provide a private AFS mount for this session.")
    afs = Path(afs_name).resolve(strict=True)
    if output is None:
        output = afs / "h3-preliminary-results"
        output.mkdir(exist_ok=True)
        if args.check_only or args.check_platform:
            output = Path(tempfile.mkdtemp(prefix="input-check-", dir=output))
    else:
        output.mkdir(parents=True, exist_ok=True)
    if args.check_only or args.check_platform:
        print("Input report:", output / "first-stage-check.json", flush=True)
        return 0 if check_only(afs, output, args.model, probe_platform=args.check_platform) else 2
    root = Path(tempfile.mkdtemp(prefix=f"first-stage-{args.case}-", dir=output))
    summary = output / (root.name + ".json")
    spec = replay.profile(args.case)
    state = dict(account=args.team, profile=spec, mode=args.mode, restored=False, runs={})

    def mark(stage, **update):
        state.update(stage=stage, **update)
        replay.save(summary, state)
        print("FIRST_STAGE", json.dumps(state, ensure_ascii=False), flush=True)

    work = None
    try:
        mark("checking-checkpoint")
        model = readable_model(args.model, afs)
        mark("checking-live-gpus", model=str(model))
        if args.platform_runtime:
            gpu = replay.platform_runtime()
            if not gpu["passed"]:
                raise RuntimeError(f"Incompatible platform runtime: {gpu}")
        else:
            gpu = check_gpu(afs)
        mark("checking-transfer", current_gpu=gpu)
        source = private_upload_dir()
        mark("restoring", source=str(source))
        work = scratch_directory(args.work_parent)
        assets = restore_from_afs(source, work, platform_runtime=args.platform_runtime)
        restored = Path(assets["restored_root"])
        verified = {}
        for mode in (("native", "reference", "compare") if args.mode == "pair" else (args.mode,)):
            mark("running-" + mode, restored=True, results=str(root))
            interpreter = ["python3"] if args.platform_runtime and not args.image_libraries else [sys.executable, "-B", "-u"]
            argv = [*interpreter, str(Path(replay.__file__).resolve()), args.case, mode,
                    "--team", args.team, "--model", str(model), "--restored", str(restored),
                    "--image", str(restored / "assets/first_frame.png"), "--output", str(root)]
            if args.platform_runtime:
                argv.append("--platform-runtime")
            if args.image_libraries:
                argv.append("--image-libraries")
            if mode == "compare":
                argv.extend(["--native-dir", str(verified["native"]), "--reference-dir", str(verified["reference"])])
            subprocess.run(argv, cwd=work, env={**os.environ, "IFAB_AFS_HOME": str(afs),
                                                "IFAB_OUTPUT_DIR": str(output)}, check=True)
            dirs = list(root.glob(f"{args.case}-{mode}-*/run.json"))
            if len(dirs) != 1:
                raise ValueError(f"expected one finished {mode} run in {root}")
            finished = json.loads(dirs[0].read_text(encoding="utf-8"))
            expected = "compared" if mode == "compare" else "verified"
            if (finished.get("stage") != expected or finished.get("profile") != spec or
                    finished.get("mode") != mode):
                raise ValueError(f"{mode} exited without a {expected} result for {args.case}")
            verified[mode] = dirs[0].parent
            state["runs"][mode] = str(verified[mode])
            mark("finished-" + mode)
        if args.mode == "pair":
            mark("checking-pair-evidence")
            state["paired_summary"] = paired_summary(verified, spec)
        mark("complete")
    except Exception as exc:
        mark("incomplete", failed_at=state["stage"], error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if work is not None:
            shutil.rmtree(work)


if __name__ == "__main__":
    raise SystemExit(main())
