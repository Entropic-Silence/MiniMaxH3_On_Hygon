"""Eight-card FL2VA release with resident decoding and shape-dispatched visual LayerNorm."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
PARENT = "74fb875a82879ac87f83a2cf789a7ea1a1756913446832768fae987dcb06e0ee"
NATIVE = "4f458823d5137d80ab8cfb581a728fdd5ca6128112c5120929615ae6e0bff94d"
SCREEN = "482c0d24f2517af994ea837e944640580c66a22368b76e0b696cdd2864d70fbd"


def load_source(filename, digest, directories):
    for directory in directories:
        path = directory / filename
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            spec = importlib.util.spec_from_file_location(path.stem, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError(f"Missing verified {filename}")


def encode(engine, input_ids, inputs):
    from ._h3_refiner_cache import REQUEST

    if REQUEST.get() is None:
        return engine.forward_raw(input_ids, **inputs)
    shapes = [list(value.shape) for value in inputs["pixel_values"]]
    eligible = shapes == [[864, 1536]]
    print("H3_VISUAL_NORM_ROUTE", json.dumps({"pixel_shapes": shapes, "welford": eligible}), flush=True)
    if eligible:
        from . import _h3_welford_kernel as norm
        return norm.native_forward(engine, input_ids, inputs, HERE, True, SCREEN)
    return engine.forward_raw(input_ids, **inputs)


def install_visual(tree, norm):
    folder = tree / "attention-identity-default-v1/python/infinilm/multimodal"
    cli = folder / "minimax_h3.py"
    anchor = "            output = self.engine.forward_raw(input_ids, **native_inputs)"
    replacement = ("            from ._h3_visual_norm_route import encode\n"
                   "            output = encode(self.engine, input_ids, native_inputs)")
    source = cli.read_text(encoding="utf-8")
    if cli.is_symlink() or source.count(anchor) != 1:
        raise ValueError("Expected a unique native condition-encoder entry")
    updated = source.replace(anchor, replacement)
    compile(updated, str(cli), "exec")
    norm_file = Path(norm.__file__).resolve(strict=True)
    files = {folder / "_h3_visual_norm_route.py": Path(__file__).resolve(strict=True),
             folder / "_h3_welford_kernel.py": norm.checked(norm_file, NATIVE)}
    libs = {"libh3_welford_dispatch.so": norm.BRIDGE,
            **{f"h3_vision_welford_{width}.so": digest for width, digest in norm.KERNELS.items()}}
    for name, digest in libs.items():
        files[folder / name] = norm.checked(norm_file.parent / name, digest)
    if any(target.exists() or target.is_symlink() for target in files):
        raise FileExistsError("Visual LayerNorm already installed in the restored tree")
    for target, original in files.items():
        shutil.copyfile(original, target)
    cli.write_bytes(updated.encode("utf-8"))


def records(log, marker):
    prefix = marker + " "
    return [json.loads(line[len(prefix):]) for line in log.splitlines() if line.startswith(prefix)]


def validate_route(log, tiles, norm):
    if tiles == [7] * 6 + [0, 0]:
        eligible, rows = True, 864
    elif tiles == [14] * 8:
        eligible, rows = False, 2304
    else:
        raise ValueError("Unrecognized release audit profile")
    route = {"pixel_shapes": [[rows, 1536]], "welford": eligible}
    if records(log, "H3_VISUAL_NORM_ROUTE") != [route]:
        raise ValueError("Unexpected formal visual LayerNorm route")
    hits = records(log, "H3_VISION_WELFORD")
    if not eligible:
        if hits:
            raise ValueError("Specialized kernel executed for a different visual shape")
        return route
    hit, = hits
    if (hit["enabled"] is not True or hit["calls"] != [[1] * 58 for _ in range(8)]
            or hit["kernels"] != {str(k): v for k, v in norm.KERNELS.items()}
            or hit["bridge"] != norm.BRIDGE or hit["core"] != norm.CORE
            or hit["runner"] != NATIVE or hit["screen"] != SCREEN):
        raise ValueError("Unverified eight-rank visual LayerNorm dispatch")
    return dict(route, calls=hit["calls"], kernels=hit["kernels"], bridge=hit["bridge"], screen=SCREEN)


def main():
    if "--rank-only" in sys.argv[1:]:
        raise SystemExit("This combined release requires CPU decoder staging. Use --case or --native-only to select runs.")
    directories = [HERE, Path(os.environ["IFAB_AFS_HOME"]) / "h3-bw-release-checks-dec01"]
    parent = load_source("run_rank_release.py", PARENT, directories)
    norm = load_source("run_welford_native.py", NATIVE, directories)
    rank_install, rank_coverage = parent.install_both, parent.coverage

    def install(tree, base, **options):
        rank_install(tree, base, **options)
        install_visual(tree, norm)

    def coverage(log, tiles, **options):
        result = rank_coverage(log, tiles, **options)
        result["visual_layer_norm"] = validate_route(log, tiles, norm)
        return result

    with (patch.object(parent, "install_both", install), patch.object(parent, "coverage", coverage),
          patch.object(parent, "__file__", __file__)):
        parent.main()


if __name__ == "__main__":
    main()
