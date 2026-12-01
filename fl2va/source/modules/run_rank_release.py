"""Generate FL2VA with parallel DiT finalization, optional CPU decoding-weight staging, and fresh references."""
import argparse
from functools import partial
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
import sys
from unittest.mock import patch


FINALIZER = "6d7ce506f2b705b2a9b4a718de36c95e727ee965c1224fa85f6c2d371f42c5f0"
RELEASE = "060cb8520fa79d4cb5e701de0c0ee655c765779a39f41a449f5aab2b7e617c6f"
PROFILE_HELPER = "f52cbe9d463b199947371b9e570686d2da55e634c78bc2e45cda616890c5460d"
CPU_RELEASE = "8df278c4c3017a83b783844e2151b7577f3150fcc3eb71f75476834b83d1d7db"


def pinned(name, digest):
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.origin or hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected release source for {name}")
    return importlib.import_module(name)


def install_both(tree, base, *, case, cpu_release, cpu, finalizer, check_bytes):
    # Install the mapped release once. The decoder's post-install handling then
    # uses the same pinned conversion and optional weight fingerprint as its own release.
    def place_modules(tree, base, enabled, case):
        finalizer.install(tree, base, enabled=True, case=case)
        cpu.configure(tree / "attention-identity-default-v1/python/infinilm/multimodal", enabled)

    with patch.object(cpu, "install", place_modules):
        cpu_release.install(tree, base, case=case, cpu=cpu, check_bytes=check_bytes)


def coverage(log, tiles, *, release, finalizer, combined, cpu_release=None, check_bytes=True):
    with patch.object(combined, "BINARY", finalizer.PROFILE_BINARY):
        if cpu_release is None:
            dispatch = release.coverage(log, tiles)
        else:
            dispatch = cpu_release.coverage(log, tiles, release=release, check_bytes=check_bytes)
            dispatch["cpu_release_sha256"] = CPU_RELEASE
    ranks = finalizer.verify_ranks(log, "B")
    if ranks["preprocess_seconds"] > dispatch["dit_load_seconds"]["load"] + 0.001:
        raise ValueError("Finalization wall time exceeds the enclosing DiT load")
    dispatch.update(rank_finalize=ranks, mapped_release_sha256=RELEASE)
    return dispatch


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--rank-only", action="store_true")
    args, sys.argv[1:] = parser.parse_known_args()
    check_bytes = "--native-only" not in sys.argv[1:]
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    folders = ("h3-fl2va-sequence-release", "h3-historical-qkv-blas", "h3-sequence-graph",
               "h3-resident-graph-native", "h3-graph-setup-schedule", "h3-dit-shard-prefetch",
               "h3-bw-dense-and-loading-dec01", "h3-bw-release-checks-dec01")
    sys.path[1:1] = [str(afs / name) for name in folders]
    release = pinned("run_mapped_release_v2", RELEASE)
    pinned("run_mapped_dit", release.MAPPED)
    combined = pinned("run_combined_blocks", release.COMBINED)
    pinned("run_weight_profile", PROFILE_HELPER)
    finalizer = pinned("run_rank_finalize", FINALIZER)
    reference = pinned("run_linear_reference", release.REFERENCE)
    cpu_release = None
    helper_file = "_h3_staged_upload.py"
    install = partial(finalizer.install, enabled=True)
    if not args.rank_only:
        cpu_release = pinned("run_cpu_decoder_release", CPU_RELEASE)
        cpu = pinned("run_cpu_decoder", cpu_release.CPU)
        helper_file = "_h3_cpu_decoder_trial.py"
        install = partial(install_both, cpu_release=cpu_release, cpu=cpu, finalizer=finalizer, check_bytes=check_bytes)
    reference.run_reference(__file__, finalizer, helper_file, partial(install, case="historical"),
                            partial(coverage, release=release, finalizer=finalizer, combined=combined,
                                    cpu_release=cpu_release, check_bytes=check_bytes),
                            case_installers={"pod": partial(install, case="pod")})


if __name__ == "__main__":
    main()
