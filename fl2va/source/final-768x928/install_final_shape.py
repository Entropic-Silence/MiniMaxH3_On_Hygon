"""Install and verify native FL2VA for the 768 by 928 final input on eight BW1000 cards."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
DSO = "9fb056c250052ee9271e1d9df70e3fe0a1081daea0ad97260b7f9c464da15f10"
TILES = [3] * 4 + [2] * 4
GEOMETRY = [27570, 26448, 414, 708, 3447, 27576]
_formal_calls = 0


def require(ok, why):
    if not ok:
        raise ValueError(why)


def checked_edit(path, old, new):
    src = path.read_text(encoding="utf8")
    require(not path.is_symlink() and src.count(old) == 1, f"Unexpected final-shape source in {path}")
    updated = src.replace(old, new)
    compile(updated, str(path), "exec")
    path.write_bytes(updated.encode("utf8"))


def qwen_geometry(encoder, model_inputs):
    from ._h3_refiner_cache import REQUEST
    if REQUEST.get() is None:
        return
    grid = model_inputs["image_grid_thw"].tolist()
    rows = model_inputs["input_ids"].numel()
    pixels = list(model_inputs["pixel_values"].shape)
    require(rows == 708 and encoder.max_cache_len >= rows and grid == [[1, 58, 48]]
            and pixels == [2784, 1536], "Different Qwen input geometry or insufficient KV cache")
    print("H3_FINAL_QWEN", json.dumps(dict(grid=grid, pixels=pixels, tokens=rows, capacity=encoder.max_cache_len)), flush=True)


def dit_geometry(inputs):
    from ._h3_refiner_cache import REQUEST
    if REQUEST.get() is None:
        return
    global _formal_calls
    q = inputs.position_ids.shape[0]
    local = (q + 7) // 8
    rows = [q, inputs.video_indices.numel(), inputs.audio_indices.numel(), inputs.text_indices.numel(), local, local * 8]
    require(rows == GEOMETRY, f"Unexpected packed FL2VA input: {rows}")
    _formal_calls += 1
    if _formal_calls == 49:
        print("H3_FINAL_DIT", json.dumps(dict(rows=rows, calls=_formal_calls)), flush=True)


def decode_windows(par, replica, local, windows):
    from ._h3_resident_tile_graph import replay_window
    state = getattr(replica, "_tile_graph", None)
    if state is None or not windows:
        return par._decode_windows(replica, local, windows)
    batch = state[1].shape[0]
    decoded = []
    for start in range(0, len(windows), batch):
        group = windows[start:start + batch]
        result = replay_window(replica, local, group)
        decoded.extend(par._decode_windows(replica, local, group) if result is None else result)
    return decoded


def record_tiles(replicas, results, height, width):
    if (height, width) != (928, 768):
        return
    owned = [len(row) for row in results]
    require(owned == TILES, "Unexpected native tile distribution")
    print("H3_FINAL_TILES", json.dumps(dict(owned=owned,
          graph_total=[getattr(r, "_graph_tiles", 0) for r in replicas])), flush=True)


def install(tree, base, *, modules, conservative=False):
    import run_cpu_decoder as cpu
    import run_cpu_decoder_release as cpu_release
    import run_rank_finalize as finalizer
    import run_rank_release as rank
    tree, modules = Path(tree), Path(modules).resolve()
    with patch.dict(os.environ, IFAB_AFS_HOME=str(modules / "install-assets")):
        rank.install_both(tree, base, case="historical", cpu_release=cpu_release,
                          cpu=cpu, finalizer=finalizer, check_bytes=True)
    package = tree / "attention-identity-default-v1/python/infinilm"
    folder = package / "multimodal"
    helper = folder / "_h3_final_shape.py"
    require(not helper.exists(), "Final geometry already installed")
    shutil.copyfile(__file__, helper)
    init = package / "lib/__init__.py"
    original = str((modules / "run_historical_qkv.py").resolve())
    prepared = tree / "column-qkv-experiment"
    dispatch = prepared / "final_blas.py"
    if conservative:
        code = 'def install_dispatch(tree, arm):\n    print("H3_FINAL_QKV_BACKEND generic_packed", flush=True)\n'
    else:
        binary = HERE / "libh3_final_qkv.so"
        require(hashlib.sha256(binary.read_bytes()).hexdigest() == DSO, "Different final QKV adapter")
        shutil.copyfile(binary, prepared / binary.name)
        code = ('from pathlib import Path\nimport runpy\n'
                'def install_dispatch(tree, arm):\n'
                f'    api = runpy.run_path({str(modules / "run_column_blas.py")!r})\n'
                f'    api["install_dispatch"](tree,arm,binary=Path(__file__).with_name("libh3_final_qkv.so"),expected_adapter={DSO!r})\n'
                '    print("H3_FINAL_QKV_BACKEND specialized_3447", flush=True)\n')
    dispatch.write_bytes(code.encode("utf8"))
    checked_edit(init, repr(original), repr(str(dispatch)))
    limits = '    os.environ["H3_VAE_TILE_BATCH"] = ' + repr("1" if conservative else "2")
    if conservative:
        limits += '\n    os.environ["H3_QWEN_MAX_CACHE_LEN"] = "1024"'
    anchor = "    os.environ['H3_DIT_RANK_FINALIZE'] = 'parallel'"
    checked_edit(init, anchor, anchor + "\n" + limits)
    if conservative:
        # Return via the original eager warmup path; on this retry decoded weights are
        # staged only while needed and the formal decode is again bounded to batch one.
        policy = folder / "_h3_decoder_residency.py"
        anchor = '    if (task != "fl2va" or not warmup_enabled()'
        checked_edit(policy, anchor, '    if task == "fl2va":\n'
                     '        return warmup_pipeline(pipe, components, devices, task)\n' + anchor)
    cli = folder / "minimax_h3.py"
    anchor = '            input_ids = native_inputs.pop("input_ids")'
    checked_edit(cli, anchor, anchor + '\n            from ._h3_final_shape import qwen_geometry\n            qwen_geometry(self, model_inputs)')
    anchor = "        inputs.validate()"
    checked_edit(cli, anchor, anchor + '\n        from ._h3_final_shape import dit_geometry\n        dit_geometry(inputs)')
    decode = folder / "minimax_h3_vae_parallel.py"
    anchor = ("                    from ._h3_resident_tile_graph import replay_window\n"
              "                    decoded = replay_window(replica, local, windows)\n"
              "                    if decoded is None:\n"
              "                        decoded = self._decode_windows(replica, local, windows)")
    checked_edit(decode, anchor, "                    from ._h3_final_shape import decode_windows\n"
                                 "                    decoded = decode_windows(self, replica, local, windows)")
    anchor = "        results = [future.result() for future in futures]"
    checked_edit(decode, anchor, anchor + "\n        from ._h3_final_shape import record_tiles\n"
                                  "        record_tiles(self.replicas, results, height, width)")
    return dict(conservative=conservative, rows=GEOMETRY, tiles_per_clip=TILES,
                qkv_adapter_sha256=None if conservative else DSO, native_elf_sha256=finalizer.PROFILE_BINARY)


def markers(log, name):
    pattern = r"^" + re.escape(name) + r" (.+)$"
    return [json.loads(s) for s in re.findall(pattern, log, re.M)]


_CLOCK = r"(?:\d+:)?\d{2}:\d{2}"
_METER = re.compile(
    r"^(?:(?:Loading checkpoint shards|Processing files|Encoding video chunks):[ ]*)?"
    r"[ ]*(?P<pct>100|[0-9]{1,2})%\|[ ▏▎▍▌▋▊▉█#0-9]+\|[ ]*(?P<n>\d+)/(?P<total>\d+)"
    r"[ ]+\[" + _CLOCK + r"<(?:" + _CLOCK + r"|\?),[ ]*(?:\?|\d+(?:\.\d+)?)(?:it/s|s/it)\]"
    r"(?:\x1b\[A)?(?=(?:H3_(?:FINAL_(?:DIT|QWEN|QKV_BACKEND|TILES|VISUAL_NORM)|"
    r"COLUMN_(?:QKV|BLAS|STEPS)|TEXT_REFINER|MODULATION_PACKS|CPU_DECODER|DIT_(?:STAGING|"
    r"MAPPED_SOURCE|RANK_CLOCKS|RANK_FINALIZE)|VAE_(?:GRAPH_(?:BATCHES|TILES|PREPARED)|FORMAL_REUSE)) |"
    r"\[h3\.residency\] \{))",
    re.MULTILINE,
)


def normalize_progress(log):
    """Split a genuine completed tqdm rendering from the next diagnostic on the same line."""
    def separate(match):
        done, total, percent = (int(match[k]) for k in ("n", "total", "pct"))
        if total <= 0 or done > total or int(f"{100 * done / total:.0f}") != percent:
            return match[0]
        return match[0] + "\n"
    return _METER.sub(separate, log.replace("\r\n", "\n").replace("\r", "\n"))


def dispatch_checks(log, conservative, binary):
    qwen, = markers(log, "H3_FINAL_QWEN")
    dit, = markers(log, "H3_FINAL_DIT")
    require(qwen["grid"] == [[1, 58, 48]] and qwen["pixels"] == [2784,1536]
            and qwen["tokens"] == 708 and qwen["capacity"] >= 708, "Wrong formal conditioning")
    require(dit == dict(rows=GEOMETRY,calls=49), "Wrong formal DiT layout")
    qkv, = markers(log, "H3_COLUMN_QKV")
    refiner, = markers(log, "H3_TEXT_REFINER")
    packs, = markers(log, "H3_MODULATION_PACKS")
    steps, = markers(log, "H3_COLUMN_STEPS")
    require(qkv["arm"] == "B" and qkv["binary_sha256"] == binary and qkv["constructed"] == [50]*8
            and qkv["uploads_checked"] == 8 and qkv["pod_calls"] == [0]*8 and qkv["all_calls"] == [2500]*8,
            "Wrong eight-rank packed QKV counts")
    require(refiner["enabled"] and refiner["computed"] == [1]*8 and refiner["reused"] == [48]*8
            and packs == [49]*8 and len(steps)==49 and all(math.isfinite(s) and s>0 for s in steps),
            "Wrong request-scoped refiner, modulation or DiT step timings")
    backend = re.findall(r"^H3_FINAL_QKV_BACKEND (\w+)$", log, re.M)
    expected = "generic_packed" if conservative else "specialized_3447"
    require(backend == [expected], "Wrong native projection backend")
    blas = markers(log, "H3_COLUMN_BLAS")
    if conservative:
        require(not blas, "Conservative route unexpectedly entered specialized BLAS")
    else:
        require(len(blas)==1 and blas[0]["arm"]=="B" and blas[0]["prepared"]==list(range(8))
                and blas[0]["hits"]==[2450]*8 and blas[0]["extra_weight_copies"]==[0]*8,
                "Incomplete 3447-row descriptor coverage")
    tiles=markers(log,"H3_FINAL_TILES")
    require(len(tiles)==7 and all(r["owned"]==TILES for r in tiles), "Incomplete actual formal VAE clips")
    reuse = re.findall(r"^H3_VAE_FORMAL_REUSE (\d+)$",log,re.M)
    require(reuse in ([], ["8"]), "Unexpected VAE weight reuse")
    batches = markers(log,"H3_VAE_GRAPH_BATCHES")
    require(batches in ([],[[2]*8]), "Wrong VAE graph plan")
    graph = markers(log,"H3_VAE_GRAPH_TILES")
    expected_graph = [2]*8 if (batches and reuse and not conservative) else [0]*8
    require(all(r["graph_total"]==[n*i for n in expected_graph] for i,r in enumerate(tiles,1))
            and graph == ([tiles[-1]["graph_total"]] if reuse else []), "Wrong graph/eager tile execution")
    return dict(qwen=qwen,geometry=dit,qkv=qkv,projection_backend=expected,blas=blas,refiner=refiner,
                packed_adaLN_steps=packs,dit_seconds=steps,tiles=[v*7 for v in TILES],
                replayed_tiles=tiles[-1]["graph_total"],graph_batches=batches,decoder_reused_on_8_ranks=bool(reuse))


def coverage(log, conservative=False, *, modules=None):
    from contextlib import ExitStack
    with ExitStack() as scope:
        if modules:
            scope.enter_context(patch.object(sys, "path", [str(modules), *sys.path]))
        import run_combined_blocks as combined
        import run_cpu_decoder_release as cpu_release
        import run_rank_finalize as finalizer
        import run_mapped_dit as mapped
        import run_rank_release as rank
        log = normalize_progress(log)
        geometry=dispatch_checks(log,conservative,finalizer.PROFILE_BINARY)
        scope.enter_context(patch.object(combined,"read_dispatch",return_value=geometry))
        final=SimpleNamespace(coverage=lambda text,_tiles: mapped.coverage(text,"B","final"))
        return rank.coverage(log,[v*7 for v in TILES],release=final,finalizer=finalizer,combined=combined,
                             cpu_release=cpu_release,check_bytes=True)
