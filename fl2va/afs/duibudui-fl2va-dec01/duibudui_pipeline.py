"""Portable eight-GPU MiniMax-H3 launcher shared by both team entries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from functools import partial
from unittest.mock import patch
import zipfile


PAYLOAD_SHA256 = "41155ee769c2088c272b1c2880495174646c7df82fa3a5689b5357089a0d2ace"
DTK_SHA256 = "f8ca5fb24b7e64bbd4d3070a9b238a9297d5b3be8303f3cb1ae791fac761a25c"
PYTHON_BASE_SHA256 = "82dca9753f463ae30f7db0a8bb22db1ebeda29040877d3caeff21c29751fcada"


def checksum(files):
    digest = hashlib.sha256()
    for file in files:
        with file.open("rb") as source:
            for block in iter(lambda: source.read(4 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def unpack(payload, folder):
    if checksum([payload]) != PAYLOAD_SHA256:
        raise ValueError(f"Deployment payload differs: {payload}")
    with zipfile.ZipFile(payload) as archive:
        archive.extractall(folder)
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for name, expected in manifest["members"].items():
        if checksum([folder / name]) != expected:
            raise OSError(f"Incomplete deployment payload: {name}")


def local_directory(afs):
    # This directory stays alive while both child interpreters use its DSOs.
    # Some scheduler images do not grant access to the default /tmp.
    reserved = [afs]
    if os.environ.get("IFAB_OUTPUT_DIR"):
        reserved.append(Path(os.environ["IFAB_OUTPUT_DIR"]).resolve())
    choices = [Path(os.environ[k]) for k in ("SLURM_TMPDIR", "LOCAL_SCRATCH", "IFAB_LOCAL_SCRATCH",
               "IFAB_NODE_TMPDIR", "TMPDIR") if os.environ.get(k)]
    choices.extend([Path.cwd(), Path("/tmp"), Path("/var/tmp"), Path("/dev/shm")])
    for directory in dict.fromkeys(choices):
        path = directory.resolve()
        if any(path.is_relative_to(root) for root in reserved):
            continue
        try:
            return tempfile.TemporaryDirectory(prefix="h3-release-", dir=path)
        except OSError:
            continue
    raise OSError("No writable local directory for the eight-card runtime")


def asset_report(account, afs):
    import check_private_hipnn as hipnn
    import replay_puppy
    import restore_from_afs as restore
    from run_historical_from_afs import readable_model

    first = restore.private_upload_dir()
    base = {}
    for name, size, digest in restore.PARTS:
        record = restore.check_zip(first, name, size, digest)
        if not record["matched"]:
            raise ValueError(f"Original release archive differs: {name}")
        base[name] = record
    dtk = next((folder for folder in (afs / "h3-dtk2604", first / "h3-dtk2604")
                if (folder / "compat.zip.part01").is_file()), None)
    if dtk is None:
        raise FileNotFoundError("Missing h3-dtk2604/compat.zip.part01")
    sets = {"DTK": ([dtk / f"compat.zip.part{i:02d}" for i in range(1, 5)], DTK_SHA256),
            "CPython dependencies": ([afs / "h3-python-base/cp311-base.zip"], PYTHON_BASE_SHA256),
            "HIPNN": ([afs / f"h3-hipnn/{hipnn.ZIP_NAME}.part{i:02d}" for i in range(1, 6)], hipnn.ZIP_SHA)}
    runtime = {}
    for label, (paths, expected) in sets.items():
        observed = checksum(paths)
        if observed != expected:
            raise ValueError(f"{label} package differs: {paths}")
        runtime[label] = {"files": [str(p) for p in paths], "sha256": observed}
    model = readable_model(None, afs)
    return {"stage": "verified", "account": account, "payload_sha256": PAYLOAD_SHA256,
            "base_directory": str(first), "base": base, "runtime": runtime,
            "model": str(model), "model_layout": replay_puppy.checkpoint(model)}


def run_profiles(account, modules, args):
    import run_combined_blocks as combined
    import run_cpu_decoder as cpu
    import run_cpu_decoder_release as cpu_release
    import run_mapped_release_v2 as mapped
    import run_rank_finalize as finalizer
    import run_rank_release as rank
    import run_rank_welford_release as visual
    import run_shared_cases as driver
    import run_welford_native as norm

    check_bytes = not args.native_only

    def install(tree, base, case):
        # The original installer resolves its AdaLN diagnostic from a directory
        # named h3-dit-shard-prefetch. Bind only that private installation step
        # to the bundled copy. Model restoration and inference keep the real AFS.
        with patch.dict(os.environ, IFAB_AFS_HOME=str(modules / "install-assets")):
            rank.install_both(tree, base, case=case, cpu_release=cpu_release,
                              cpu=cpu, finalizer=finalizer, check_bytes=check_bytes)
        visual.install_visual(tree, norm)

    def coverage(log, tiles):
        observed = rank.coverage(log, tiles, release=mapped, finalizer=finalizer, combined=combined,
                                 cpu_release=cpu_release, check_bytes=check_bytes)
        observed["visual_layer_norm"] = visual.validate_route(log, tiles, norm)
        return observed

    options = ["--case", args.case] + (["--native-only"] if args.native_only else [])
    with patch.object(sys, "argv", [driver.__file__, *options]):
        driver.run_reference(__file__, finalizer, "_h3_cpu_decoder_trial.py",
                             partial(install, case="historical"), coverage, account=account,
                             case_installers={"pod": partial(install, case="pod")})


def main(team, payload_path):
    parser = argparse.ArgumentParser(description="Generate and verify MiniMax-H3 FL2VA on eight BW1000 GPUs.")
    parser.add_argument("--case", choices=("both", "pod", "historical"), default="both",
                        help="both profiles, 576x384 at 10 steps, or 768x768 at 50 steps")
    parser.add_argument("--native-only", action="store_true", help="generate and decode only the optimized output")
    parser.add_argument("--check-assets", action="store_true", help="check the account's runtime files and model layout")
    args = parser.parse_args()
    if team not in ("Entropic", "ljy060802"):
        raise ValueError("Unknown scheduler account")
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    with local_directory(afs) as tmp:
        modules = Path(tmp).resolve()
        unpack(Path(payload_path).resolve(strict=True), modules)
        with patch.object(sys, "path", [str(modules), *sys.path]):
            if args.check_assets:
                result = asset_report(team, afs)
                data = json.dumps(result, indent=2, allow_nan=False) + "\n"
                if os.environ.get("IFAB_OUTPUT_DIR"):
                    (Path(os.environ["IFAB_OUTPUT_DIR"]) / "result.json").write_text(data, encoding="utf8")
                print(data, end="")
            else:
                run_profiles(team, modules, args)
