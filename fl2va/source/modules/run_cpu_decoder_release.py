"""Generate POD and historical FL2VA videos with the CPU-staged decoder and fresh reference videos."""
import argparse
from functools import partial
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys


CPU = "5f3444050dcee9be439faac3a78fd97b0f05785e3d9982b090d1b39f380433f3"
RELEASE = "060cb8520fa79d4cb5e701de0c0ee655c765779a39f41a449f5aab2b7e617c6f"
WEIGHTS = "42437efe5fb04331efd9b43d976086fda0a70b3425ff96ec1ecb4b51444da256"
FOLDERS = ("h3-fl2va-sequence-release", "h3-historical-qkv-blas", "h3-sequence-graph",
           "h3-resident-graph-native", "h3-graph-setup-schedule", "h3-dit-shard-prefetch",
           "h3-bw-dense-and-loading-dec01")


def verified(name, digest, folders):
    if name in sys.modules:
        module = sys.modules[name]
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected loaded {name}")
        return module
    for folder in folders:
        file = folder / (name + ".py")
        if file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == digest:
            spec = importlib.util.spec_from_file_location(name, file)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                del sys.modules[name]
                raise
            return module
    raise FileNotFoundError(f"Missing pinned module {name}")


def weight_layout(host):
    import torch
    tensors = [*host.parameters(), *host.buffers()]
    if any(t.device.type != "cpu" or not t.is_pinned() or not t.is_contiguous()
           or (t.is_floating_point() and t.dtype != torch.bfloat16) for t in tensors):
        raise ValueError("Unexpected pinned CPU weight representation")
    return dict(tensors=len(tensors), nbytes=sum(t.numel() * t.element_size() for t in tensors))


def install(tree, base, *, cpu, case, check_bytes):
    cpu.install(tree, base, enabled=True, case=case)
    if not check_bytes:
        # The complete verification path reads the staged payload after generation. Regular native runs use metadata.
        helper = tree / "attention-identity-default-v1/python/infinilm/multimodal/_h3_cpu_decoder_trial.py"
        text = cpu.replace_once(helper.read_text(), "record = fingerprint(host)", "record = weight_layout(host)")
        text += "\n\n" + inspect.getsource(weight_layout)
        compile(text, str(helper), "exec")
        helper.write_bytes(text.encode())


def coverage(log, tiles, *, release, check_bytes):
    info = release.coverage(log, tiles)
    item, = map(json.loads, re.findall(r"^H3_CPU_DECODER (.+)$", log, re.M))
    if (item["cpu_first"] is not True or item["tensors"] != 584 or item["nbytes"] != 4847061008
            or not math.isfinite(item["staging_seconds"]) or item["staging_seconds"] <= 0
            or ("sha256" in item) != check_bytes or check_bytes and item["sha256"] != WEIGHTS):
        raise ValueError(f"Incomplete CPU decoder staging: {item}")
    return dict(**info, cpu_decoder=item, decoder_verification="sha256" if check_bytes else "tensor_layout",
                cpu_installer_sha256=CPU, mapped_release_sha256=RELEASE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--case", choices=("both", "pod", "historical"), default="both")
    parser.add_argument("--native-only", action="store_true", help="verify pinned tensor layout and generate native videos")
    opts = parser.parse_args()
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    folders = [Path(__file__).resolve().parent, *(afs / p for p in FOLDERS)]
    sys.path[1:1] = [str(p) for p in folders]
    release = verified("run_mapped_release_v2", RELEASE, folders)
    cpu = verified("run_cpu_decoder", CPU, folders)
    verified("run_mapped_dit", release.MAPPED, folders)
    verified("run_combined_blocks", release.COMBINED, folders)
    reference = verified("run_linear_reference", release.REFERENCE, folders)
    installer = partial(install, cpu=cpu, check_bytes=not opts.native_only)
    reference.run_reference(__file__, cpu, "_h3_cpu_decoder_trial.py", partial(installer, case="historical"),
                            partial(coverage, release=release, check_bytes=not opts.native_only),
                            case_installers={"pod":partial(installer, case="pod")})


if __name__ == "__main__":
    main()
