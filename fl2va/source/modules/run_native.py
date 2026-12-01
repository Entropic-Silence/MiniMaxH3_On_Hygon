"""Run the integrated native FL2VA release on the scheduler's eight-card environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
BASE = {
    "modeling_utils.py": "9205f9ac9b0ca077aba2d852354a4002a96b3fef796e1c403669c9228492038d",
    "multimodal/minimax_h3.py": "ca2b66b69297545fd2b5b9d5d2d2fca800755f6bed2c6e58b56e628b6107a98a",
    "multimodal/_h3_residency.py": "772e79ec8502b1cfa163582a90d2bd37f9bf1436a6616152508c75fefe8c61b3",
}
SOURCES = {
    "_h3_residency.py": "84b7242fe0a3fc88a975fe9846d1f629a33b1684bd8b6ce9b61d7028ba410bf9",
    "_h3_condition_cache.py": "0f32ea80306e345dbfa0e8e17a7d1262dfd14e4e3e64801e65f94ceb4e946ff1",
}
REPLAY = "36179e3634ccba62e2563833622bac04687ba4c767def8900350b5462d1f7adc"
MAPPED_READER = "026bd759f43eda87c0fb171466aab60106a2edda491e87c80a9a243fe99341c1"
STAGING = {
    "staged_release.py": "14029831cd06955a2dfcb7271938d94a61558c958c2e2957cca8f36b84dff3df",
    "_h3_staged_upload.py": "871761006650b09007fb45f1c9d4d8e5f54c862318262ab105f1327f3fb98827",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install(restored):
    """Only called on the job's unpublished, freshly restored private tree."""
    package = restored / "attention-identity-default-v1/python/infinilm"
    for name, expected in BASE.items():
        path = package / name
        if not path.resolve().is_relative_to(restored) or digest(path) != expected:
            raise ValueError(f"Unexpected restored InfiniLM source: {name}")
    for name, expected in SOURCES.items():
        if digest(HERE / name) != expected:
            raise ValueError(f"Unexpected release module: {name}")
    for name in SOURCES:
        path = package / "multimodal" / name
        if path.is_symlink():
            raise ValueError(f"Unexpected package symlink: {path}")
        shutil.copyfile(HERE / name, path)


def verify_native(folder, profile):
    run = json.loads((folder / "run.json").read_bytes())
    media = json.loads((folder / "media.json").read_bytes())
    if (run["stage"] != "verified" or run["mode"] != "native" or run["profile"] != profile
            or not run["media_verified"] or not media["passed"] or media["errors"]
            or any(media[k] != profile[k] for k in ("width", "height", "frames", "fps"))
            or abs(media["duration_seconds"] - profile["frames"] / profile["fps"]) > 0.001
            or media["audio_samples"] <= 0 or run["output_sha256"] != digest(folder / "output.mp4")):
        raise ValueError("The decoded native video failed profile verification")
    log = (folder / "generation.log").read_text(encoding="utf-8", errors="replace")
    observations = [json.loads(line.removeprefix("[h3.residency] ")) for line in log.splitlines()
                    if line.startswith("[h3.residency] {")]
    reads = [event for event in observations if event.get("event") == "selected_host_cache"]
    if reads != [{"event": "selected_host_cache", "keys": 902, "bytes": 51506191840}]:
        raise ValueError(f"Unexpected checkpoint reads: {reads}")
    calls = re.findall(r"^\s*compute\.h3_transformer\s+[\d.]+ s \((\d+) calls", log, re.M)
    if calls != [str(profile["steps"] - 1)]:
        raise ValueError(f"Unexpected number of DiT forwards: {calls}")
    return dict(cache=reads[0], dit_calls=int(calls[0]), media=media, sha256=run["output_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("pod", "historical"), default="pod")
    parser.add_argument("--team", choices=("ljy060802", "Entropic"), required=True)
    parser.add_argument("--with-reference", action="store_true",
                        help="also generate a fresh PyTorch reference and measure official SSIM")
    parser.add_argument("--resident-vae", action="store_true",
                        help="retain decoder weights across warmup when every GPU has enough memory")
    parser.add_argument("--mapped-qwen", action="store_true",
                        help="map the live condition encoder weights directly from Linux checkpoint files")
    parser.add_argument("--staged-dit-workers", type=int, choices=(1, 4, 8, 16),
                        help="use a single pinned shard for eight-rank DiT uploads")
    args = parser.parse_args()
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    output = Path(os.environ["IFAB_OUTPUT_DIR"]).resolve(strict=True)
    projects = [HERE, afs / "h3-fl2va-qwen", afs / "h3-original"]
    project = next((p for p in projects if (p / "replay_puppy.py").is_file()
                    and digest(p / "replay_puppy.py") == REPLAY), None)
    if project is None:
        raise FileNotFoundError("The verified platform replay is missing from this account's AFS")
    sys.path.insert(0, str(project))
    import replay_puppy as replay
    from restore_from_afs import restore_from_afs
    from run_historical_from_afs import paired_summary, readable_model

    profile = replay.profile(args.case)
    run_root = Path(tempfile.mkdtemp(prefix="native-release-", dir=output))
    result = run_root / "result.json"
    record = dict(account=args.team, profile=profile, stage="restoring", source_sha256=SOURCES)
    replay.save(result, record)
    work = None
    try:
        model = readable_model(None, afs)
        assets = restore_from_afs(platform_runtime=True)
        work = Path(assets["work"])
        restored = Path(assets["restored_root"]).resolve()
        install(restored)
        if args.mapped_qwen:
            if digest(HERE / "mapped_condition.py") != MAPPED_READER:
                raise ValueError("Unexpected file-backed Qwen reader")
            import mapped_condition
            record["mapped_source_sha256"] = mapped_condition.install(restored)
        if args.staged_dit_workers:
            for name, expected in STAGING.items():
                if digest(HERE / name) != expected:
                    raise ValueError(f"Unexpected staged upload source: {name}")
            import staged_release
            record["staged_source_sha256"] = staged_release.install(restored, args.staged_dit_workers)
            record["staged_dit_workers"] = args.staged_dit_workers
        if args.resident_vae:
            import resident_release
            resident_release.install(restored)
            record["resident_source_sha256"] = resident_release.SOURCES
        runs = {}
        for mode in (("native", "reference", "compare") if args.with_reference else ("native",)):
            record["stage"] = mode
            replay.save(result, record)
            argv = ["python3", str(project / "replay_puppy.py"), args.case, mode, "--platform-runtime",
                    "--team", args.team, "--model", str(model), "--restored", str(restored),
                    "--image", str(restored / "assets/first_frame.png"), "--output", str(run_root)]
            if mode == "compare":
                argv += ["--native-dir", str(runs["native"]), "--reference-dir", str(runs["reference"])]
            if args.resident_vae and mode == "native":
                argv.insert(1, str(HERE / "resident_release.py"))
            subprocess.run(argv, cwd=work, check=True)
            folder, = run_root.glob(f"{args.case}-{mode}-*")
            runs[mode] = folder
            if mode == "native":
                record["native"] = verify_native(folder, profile)
                if args.mapped_qwen:
                    log = (folder / "generation.log").read_text(errors="replace")
                    record["native"]["mapped"] = mapped_condition.coverage(log, record["native"]["cache"])
                if args.staged_dit_workers:
                    log = (folder / "generation.log").read_text(errors="replace")
                    events = re.findall(r"^H3_DIT_STAGING(_FALLBACK)? (\{.*\})$", log, re.M)
                    if len(events) != 1:
                        raise RuntimeError("Expected one eight-rank DiT upload decision")
                    fallback, detail = events[0]
                    upload = json.loads(detail)
                    if not fallback and (upload["workers"] != args.staged_dit_workers
                            or (upload["shards"], upload["capacity"], upload["copied"], upload["payload"],
                                upload["independent"]) != (14, 4933368232, 66280504216, 66280430080, 0)):
                        raise RuntimeError(f"Incomplete staged DiT upload: {upload}")
                    record["native"]["staging_fallback" if fallback else "staging"] = upload
                if args.resident_vae:
                    log = (folder / "generation.log").read_text(errors="replace")
                    if log.count("H3_VAE_POLICY per-rank-admission") != 1:
                        raise RuntimeError("Resident CLI execution was not observed")
                    record["native"]["decoder_reused_on_8_ranks"] = log.count("H3_VAE_FORMAL_REUSE 8") == 1
        if args.with_reference:
            record["paired_summary"] = paired_summary(runs, profile)
        record["stage"] = "complete"
    except Exception as exc:
        record.update(stage="failed", error=str(exc))
        raise
    finally:
        replay.save(result, record)
        if work is not None:
            shutil.rmtree(work)


if __name__ == "__main__":
    main()
