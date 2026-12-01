"""Optional NineToothed visual LayerNorm for one 768 by 928 FL2VA image."""
import hashlib
from pathlib import Path
import shutil


BRIDGE = "edad275bd866b417e30f336c081f5db4d460ebfa098bb9a918129c7b6eea0ce5"
HELPER = "4f458823d5137d80ab8cfb581a728fdd5ca6128112c5120929615ae6e0bff94d"
KERNELS = {1152: "bdd3b69f1647cd74c48fb822e2003cf89ae2b6a4f1ebee57b4c4254759c98416",
           4608: "cf0f58724ea5624246d303cddea0b07d75cd843712d2672fa56156493cd91337"}


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Visual LayerNorm source mismatch: {path}")
    return path


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected final inference source around {old!r}")
    return text.replace(old, new)


def encode(engine, ids, inputs):
    # Dispatch depends on the actual processor tensor. The warmup, alternate image grids
    # and multi-image requests retain the original forward.
    if [list(p.shape) for p in inputs["pixel_values"]] != [[2784, 1536]]:
        return engine.forward_raw(ids, **inputs)
    from . import _h3_final_norm_worker as worker
    return worker.native_forward(engine, ids, inputs, Path(__file__).parent, True, None)


def install(tree, modules, overlay_dir):
    folder = tree / "attention-identity-default-v1/python/infinilm/multimodal"
    cli = folder / "minimax_h3.py"
    source = cli.read_text(encoding="utf-8")
    # Accept either the unchanged native call or the existing POD-only dispatcher.
    raw = "            output = self.engine.forward_raw(input_ids, **native_inputs)"
    prior = ("            from ._h3_visual_norm_route import encode\n"
             "            output = encode(self.engine, input_ids, native_inputs)")
    new = ("            from ._h3_final_visual_route import encode\n"
           "            output = encode(self.engine, input_ids, native_inputs)")
    source = replace_once(source, prior if prior in source else raw, new)
    worker = checked(modules / "run_welford_native.py", HELPER).read_text(encoding="utf-8")
    worker = replace_once(worker, 'BRIDGE = "357e44f2d719a232437747d0154a767b3b24725f3ed6d6fb09d7cb4f72fed6e4"',
                          f'BRIDGE = "{BRIDGE}"')
    worker = replace_once(worker, '"libh3_welford_dispatch.so", BRIDGE', '"libh3_final_norm.so", BRIDGE')
    worker = replace_once(worker, 'print("H3_VISION_WELFORD",', 'print("H3_FINAL_VISUAL_NORM",')
    worker = replace_once(worker, "screen=screen_sha, argv=argv",
                          "pixel_shape=[2784,1536], reduced_rows=[2784,696], argv=argv")
    worker = replace_once(worker, "    from infinilm.multimodal._h3_refiner_cache import REQUEST\n"
                          "    if REQUEST.get() is None:\n        return engine.forward_raw(ids, **inputs)\n", "")
    target = folder / "_h3_final_norm_worker.py"
    route = folder / "_h3_final_visual_route.py"
    if any(p.exists() or p.is_symlink() for p in (target, route, folder / "libh3_final_norm.so")) or cli.is_symlink():
        raise ValueError("Final visual gate requires a fresh restored tree")
    compile(source, str(cli), "exec")
    compile(worker, str(target), "exec")
    for width, digest in KERNELS.items():
        name = f"h3_vision_welford_{width}.so"
        origin = checked(modules / name, digest)
        dest = folder / name
        if dest.is_file():
            checked(dest, digest)
        else:
            shutil.copyfile(origin, dest)
    shutil.copyfile(checked(overlay_dir / "libh3_final_norm.so", BRIDGE), folder / "libh3_final_norm.so")
    shutil.copyfile(__file__, route)
    target.write_bytes(worker.encode())
    cli.write_bytes(source.encode())
    return {"bridge": BRIDGE, "kernels": KERNELS, "enabled_pixel_shape": [2784,1536],
            "narrow_output": [2784,1152], "wide_output": [696,4608]}
