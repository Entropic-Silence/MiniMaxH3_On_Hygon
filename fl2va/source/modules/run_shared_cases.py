"""Run the resident FP16 operand candidate and fresh PyTorch references for both video profiles."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

def run_reference(entry, helper, helper_file, install_candidate, read_coverage, *, case_installers=None, account):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("pod", "historical", "both"), default="both")
    parser.add_argument("--native-only", action="store_true",
                        help="generate and verify the selected native videos without running the PyTorch comparison")
    args = parser.parse_args()
    selection = args.case
    cases = ("pod", "historical") if selection == "both" else (selection,)
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    out = Path(os.environ["IFAB_OUTPUT_DIR"]).resolve(strict=True)
    # All modules are loaded from the verified local bundle.
    import resident_release
    import run_native
    base_install = resident_release.install
    report = dict(stage="starting", cases={}, with_reference=not args.native_only,
                  runner_sha256=run_native.digest(Path(__file__)), entry_sha256=run_native.digest(Path(entry)),
                  helper_sha256=run_native.digest(Path(helper.__file__)))

    def save():
        temp = out / "result.tmp"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(out / "result.json")

    def install(tree):
        installer = (case_installers or {}).get(case, install_candidate)
        installer(tree, base_install)
        folder = tree / "attention-identity-default-v1/python/infinilm/multimodal"
        report["effective_vae_sources"] = {n: run_native.digest(folder / n) for n in
            ("minimax_h3_vae_parallel.py", "_h3_decoder_residency.py", helper_file)}

    try:
        for case in cases:
            report["stage"] = case
            save()
            case_dir = out / case
            case_dir.mkdir()
            argv = [run_native.__file__, "--team", account, "--case", case, "--mapped-qwen",
                    "--resident-vae", "--staged-dit-workers", "16"]
            if not args.native_only:
                argv.append("--with-reference")
            with (patch.dict(os.environ, IFAB_OUTPUT_DIR=str(case_dir)), patch.object(sys, "argv", argv),
                  patch.object(resident_release, "install", install)):
                run_native.main()
            receipt, = case_dir.glob("native-release-*/result.json")
            rec = json.loads(receipt.read_bytes())
            log, = receipt.parent.glob(f"{case}-native-*/generation.log")
            content = log.read_text(errors="replace")
            expected = [7]*6 + [0, 0] if case == "pod" else [14]*8
            if rec["stage"] != "complete" or not rec["native"]["decoder_reused_on_8_ranks"]:
                raise ValueError(f"Incomplete {case} decoder coverage")
            case_result = dict(receipt=str(receipt.relative_to(out)), profile=rec["profile"],
                               native=rec["native"], **read_coverage(content, expected))
            if args.native_only:
                case_result["timings_seconds"] = {}
                for key in ("model.warmup", "compute.h3_transformer", "output.video_vae_decode",
                            "generation.pipeline_total", "total.end_to_end"):
                    seconds, = re.findall(r"^\s*" + re.escape(key) + r"\s+([\d.]+) s\b", content, re.M)
                    case_result["timings_seconds"][key] = float(seconds)
            else:
                case_result["paired"] = rec["paired_summary"]
            report["cases"][case] = case_result
        report["stage"] = "complete"
    except BaseException as exc:
        report.update(stage="failed", error=repr(exc))
        raise
    finally:
        save()


def linear_coverage(log, expected):
    prepared, = re.findall(r"^H3_VAE_LINEAR_PREPARE (\[.*\])$", log, re.M)
    tiles, = re.findall(r"^H3_VAE_LINEAR_TILES (\[.*\])$", log, re.M)
    if json.loads(prepared) != [436] * 8 or json.loads(tiles) != expected:
        raise ValueError("Incomplete FP16 resident VAE coverage")
    return dict(tiles=expected)


def main():
    import run_resident_half_linear as linear
    run_reference(__file__, linear, "_h3_vae_half_linear.py", linear.install, linear_coverage)


if __name__ == "__main__":
    main()
