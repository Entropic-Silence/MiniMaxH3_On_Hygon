"""Eight-card MiniMax-H3 final profile. Run without options for a fresh native, PyTorch and SSIM comparison."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from types import ModuleType
from unittest.mock import patch


HERE = Path(__file__).resolve()
CASE = "final"
INPUTS = {'template': ('final-template.png', 'b97c3487ca35da0c803fba3787cf2b7f936d3d4595548ae5b7b576c19934be54'), 'guide': ('pod-guide.jpeg', '1e71abf29876f248088a11211a350ed3d26a0c68aa34f6e45738771eb2d45a22')}
INPUT_ENV = "MINIMAX_FINAL_INPUT_SOURCE"


def input_record():
    return INPUTS[os.environ.get(INPUT_ENV, "template")]


def input_file():
    filename, expected = input_record()
    afs = Path(os.environ["IFAB_AFS_HOME"])
    path = afs / "minimax-final-inputs" / filename
    if sha(path) != expected:
        raise ValueError(f"Official first-frame checksum differs: {path}")
    return path.resolve()

TEAMS = {
    "Entropic": ("h3-hygon-final-dec01", "hygon_fl2va_runtime.py", "hygon_fl2va_assets.zip"),
    "ljy060802": ("duibudui-fl2va-dec01", "duibudui_pipeline.py", "duibudui_inference.zip"),
}
CORE = "b1703a9217eea185304d72f0fd680864a13d06b60685cbb2d6602831d4c45a42"
PAYLOAD = "41155ee769c2088c272b1c2880495174646c7df82fa3a5689b5357089a0d2ace"
REPLAY = "36179e3634ccba62e2563833622bac04687ba4c767def8900350b5462d1f7adc"


def profile():
    return dict(task="fl2va",case=CASE, width=768, height=928, steps=50, frames=124, fps=24,
                duration_seconds=124/24, audio_required=True, seed=42, prompt="A dog falls asleep",
                image_sha256=input_record()[1], gpus=list(range(8)))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_bytes((json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode())
    temp.replace(path)


def load_at(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dependencies(afs, requested):
    teams = [requested] if requested else [t for t,(d,_,_) in TEAMS.items() if (afs/d).is_dir()]
    if len(teams) != 1:
        raise RuntimeError("Select --team Entropic or --team ljy060802 for this account's installed base")
    team, = teams
    directory, runtime, assets = TEAMS[team]
    runtime, assets = afs/directory/runtime, afs/directory/assets
    if sha(runtime) != CORE or sha(assets) != PAYLOAD:
        raise ValueError("Installed FL2VA core or payload hash changed")
    return team, load_at(runtime, "h3_frozen_core"), assets


def final_replay(modules, fraction):
    # Retain all model, original-entry and dependency seals, GPU checks, actual
    # media decoder and official comparator. Only the profile selection changes.
    path = modules/"replay_puppy.py"
    if sha(path) != REPLAY:
        raise ValueError("Unexpected verified platform replay")
    src = path.read_text(encoding="utf8")
    changes = [
        ('choices=("pod","historical"), default="historical"', f'choices=({CASE!r},), default={CASE!r}'),
        ('purpose = "historical performance regression" if args.case=="historical" else "preliminary guide 576x384"',
         'purpose = "Eight-card final FL2VA 768x928"'),
        ('flags += (["--legacy-memory-fraction","0.4"] if args.case=="historical" else\n'
         '                      ["--legacy-text-gpus","0,1,2,3","--legacy-transformer-gpus","4,5,6,7"])',
         f'flags += ["--legacy-memory-fraction", {fraction!r}]'),
    ]
    changes.append(('require(image and digest(image)==IMAGE,', 
                    'require(image and digest(image)==' + repr(input_record()[1]) + ',')) 
    for before, after in changes:
        if src.count(before) != 1:
            raise ValueError("Platform replay source does not match the final-profile edit")
        src = src.replace(before, after)
    module = ModuleType("h3_final_replay")
    module.__file__ = str(path)
    exec(compile(src,str(path),"exec"),module.__dict__)
    module.profile = lambda case: profile()
    return module


def child(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("native", "reference", "compare"))
    parser.add_argument("team", choices=TEAMS)
    for name in ("modules","tree","model","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("fraction",choices=("0.4","0.32"))
    parser.add_argument("comparison_inputs",nargs="*",type=Path)
    opts = parser.parse_args(argv)
    replay = final_replay(opts.modules,opts.fraction)
    sys.path.insert(0,str(opts.modules))
    if opts.mode == "native":
        import resident_release
        original = replay.platform_script
        def select_cli(temp, entry, tree, env, **kwargs):
            if entry == tree/"h3-extreme/InfiniLM/examples/minimax_h3.py":
                if sha(entry) != resident_release.BASE_CLI:
                    raise ValueError("Changed original CLI")
                entry = entry.parent/"resident"/entry.name
                if sha(entry) != resident_release.SOURCES["minimax_h3.py"]:
                    raise ValueError("Unexpected native resident CLI")
            return original(temp, entry, tree, env, **kwargs)
        replay.platform_script = select_cli
    args = [replay.__file__, CASE, opts.mode, "--platform-runtime", "--team", opts.team,
            "--model", str(opts.model), "--restored", str(opts.tree), "--image", str(input_file()),
            "--output", str(opts.out)]
    if opts.mode == "compare":
        native, ref = opts.comparison_inputs
        args.extend(["--native-dir",str(native),"--reference-dir",str(ref)])
    elif opts.comparison_inputs:
        raise ValueError("Only comparison accepts input movie directories")
    with tempfile.TemporaryDirectory(dir=opts.tree.parent) as tmp, patch.object(sys,"argv",args):
        replay.main(Path(tmp))


@contextmanager
def restored(modules, installer, conservative, vision=None):
    from restore_from_afs import restore_from_afs
    import mapped_condition, resident_release, run_native, staged_release
    assets = restore_from_afs(platform_runtime=True)
    root, work = Path(assets["restored_root"]), Path(assets["work"])
    try:
        run_native.install(root)
        mapped_condition.install(root)
        staged_release.install(root,16)
        install_info = None
        if installer:
            install_info = installer.install(root, resident_release.install, modules=modules, conservative=conservative)
            if vision is not None:
                vision.install(root, modules, HERE.parent)
        yield root, install_info
    finally:
        if root.parent != work or not work.name.startswith("h3-first-stage-"):
            raise ValueError("Unexpected restoration scratch directory")
        shutil.rmtree(work)


def invoke(mode, team, modules, tree, model, folder, *, fraction="0.4", comparison=()):
    folder.mkdir()
    argv = ["python3",str(HERE),"--inner",mode,team,str(modules),str(tree),str(model),str(folder),fraction]
    started = time.monotonic()
    completed = subprocess.run([*argv,*map(str,comparison)],cwd=tree.parent)
    dirs = list(folder.glob(CASE+"-"+mode+"-*"))
    if completed.returncode:
        log = dirs[0]/"generation.log" if len(dirs)==1 else None
        text = log.read_text(encoding="utf8",errors="replace")[-32768:] if log and log.is_file() else ""
        oom = re.search(r"(?:HIP|CUDA) out of memory|(?:torch\.)?(?:cuda\.)?OutOfMemoryError|hipErrorOutOfMemory",
                        text, re.IGNORECASE)
        detail = f"{mode} exited {completed.returncode}; see {log or folder}"
        if oom:
            raise MemoryError(detail)
        raise RuntimeError(detail)
    if len(dirs)!=1:
        raise ValueError(f"Incomplete {mode} result directory")
    out, = dirs
    rec = read(out/"run.json")
    if rec.get("mode") != mode or rec.get("account") != team or rec.get("profile") != profile():
        raise ValueError("Different team, profile or backend in result")
    if mode == "compare":
        if rec["stage"] != "compared":
            raise ValueError("Comparison did not finish")
        return out, {"process_wall_seconds":time.monotonic()-started}
    spec = profile()
    media = read(out/"media.json")
    flags = rec["cli_args"]
    expected = {"--width":"768","--height":"928","--seed":"42","--num-frames":"124","--steps":"50",
                "--gpus":"0,1,2,3,4,5,6,7","--first-frame":str(input_file()),
                "--text":spec["prompt"],"--output":str(out/"output.mp4")}
    log = (out/"generation.log").read_text(encoding="utf8",errors="replace")
    count = re.findall(r"^\s*compute\.h3_transformer\s+[\d.]+ s \((\d+) calls",log,re.M)
    hw = rec["platform_runtime"]
    if (rec["stage"] != "verified" or rec["media_verified"] is not True or not hw["passed"]
            or hw["bf16_ordinals"] != list(range(8)) or hw["architectures"] != ["gfx936"]*8
            or flags[0] != "fl2va" or any(flags.count(k)!=1 or flags[flags.index(k)+1]!=v for k,v in expected.items())
            or (mode=="reference")!=("--legacy" in flags) or count != ["49"] or not media["passed"] or media["errors"]
            or any(media[k] != spec[k] for k in ("width","height","frames","fps")) or media["audio_samples"]<=0
            or not math.isclose(media["duration_seconds"],124/24,abs_tol=0.001)
            or sha(out/"output.mp4") != rec["output_sha256"]):
        raise ValueError(f"Final {mode} CLI, GPU or decoded video failed verification")
    timings={name:float(sec) for name,sec in re.findall(r"^\s*([\w.]+)\s+([\d.]+) s(?:\s|$)",log,re.M)}
    return out,dict(movie_sha256=rec["output_sha256"],media=media,dit_calls=int(count[0]),timings_seconds=timings,
                    process_wall_seconds=time.monotonic()-started)


def visual_coverage(log, enabled):
    tag = "H3_FINAL_VISUAL_NORM "
    rows = [json.loads(line[len(tag):]) for line in log.splitlines() if line.startswith(tag)]
    if not enabled:
        if rows:
            raise ValueError("Unexpected experimental visual LayerNorm dispatch")
        return {"enabled":False}
    if len(rows) != 1 or rows[0].get("calls") != [[1]*58 for _ in range(8)]:
        raise ValueError("Missing eight-rank, 58-site final visual LayerNorm dispatch")
    return rows[0]


def execute(team, modules, out, mode, conservative, vision_welford):
    from run_historical_from_afs import readable_model, paired_summary
    model = readable_model(None, Path(os.environ["IFAB_AFS_HOME"]))
    modes = ["native","reference"] if mode=="both" else [mode]
    installer_path = HERE.with_name("install_final_shape.py")
    installer = load_at(installer_path,"h3_final_install") if "native" in modes else None
    vision_path = HERE.with_name("final_visual_norm.py")
    vision = load_at(vision_path,"h3_final_visual") if vision_welford else None
    receipt = out/"result.json"
    result = dict(stage="restoring",case=CASE,profile=profile(),team=team,mode=mode,
                  entry_sha256=sha(HERE),base_core_sha256=CORE,base_payload_sha256=PAYLOAD,model=str(model),
                  installer_sha256=sha(installer_path) if installer else None,vision_welford=vision_welford,
                  visual_source_sha256=sha(vision_path) if vision else None,runs={},attempts=[])
    save(receipt,result)
    folders = {}
    try:
        with ExitStack() as stack:
            tree, installed = stack.enter_context(restored(modules,installer,conservative,vision))
            result["native_install"]=installed
            for backend in modes:
                fraction = "0.4"
                for attempt in range(1,3):
                    label = backend+f"-attempt-{attempt}"
                    result["stage"] = label
                    save(receipt,result)
                    try:
                        folder, row = invoke(backend,team,modules,tree,model,out/label,fraction=fraction)
                    except MemoryError as error:
                        result["attempts"].append(dict(label=label,stage="gpu_oom",error=str(error)))
                        save(receipt,result)
                        if attempt==2 or backend=="native" and conservative:
                            raise
                        if backend=="native":
                            stack.close()
                            conservative=True
                            tree, installed=stack.enter_context(restored(modules,installer,True,vision))
                            result["native_install"]=installed
                        else:
                            fraction="0.32"
                        continue
                    if backend == "native":
                        raw_log = (folder/"generation.log").read_text(encoding="utf8", errors="replace")
                        log = installer.normalize_progress(raw_log)
                        row["dispatch"] = installer.coverage(log,conservative=conservative)
                        row["visual_layer_norm"] = visual_coverage(log,vision_welford)
                    row["directory"] = folder.relative_to(out).as_posix()
                    row["conservative_native"] = conservative if backend=="native" else None
                    row["legacy_memory_fraction"] = float(fraction) if backend=="reference" else None
                    folders[backend] = folder
                    result["runs"][backend] = row
                    result["attempts"].append(dict(label=label,stage="verified"))
                    save(receipt,result)
                    break
            if mode=="both":
                result["stage"]="comparing"
                save(receipt,result)
                folder,_ = invoke("compare",team,modules,tree,model,out/"comparison",
                                  comparison=(folders["native"],folders["reference"]))
                folders["compare"]=folder
                result["paired_summary"]=paired_summary(folders,profile())
                result["comparison_directory"]=folder.relative_to(out).as_posix()
            result["stage"]="complete"
    except Exception as exc:
        result.update(stage="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save(receipt,result)
    print("H3_FINAL_RESULT",json.dumps(result,ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--team",choices=TEAMS)
    p.add_argument("--input-source",choices=INPUTS,default="template")
    select=p.add_mutually_exclusive_group()
    select.add_argument("--native-only",action="store_true")
    select.add_argument("--reference-only",action="store_true")
    p.add_argument("--conservative",action="store_true",help="start with the lower-memory native route")
    p.add_argument("--vision-welford",action="store_true",help="use the experimental final-shape visual LayerNorm")
    args=p.parse_args()
    os.environ[INPUT_ENV] = args.input_source
    input_file()
    if args.reference_only and (args.conservative or args.vision_welford):
        p.error("--conservative and --vision-welford apply only to native inference")
    afs=Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    out=Path(os.environ["IFAB_OUTPUT_DIR"]).resolve(strict=True)
    team,core,payload=dependencies(afs,args.team)
    mode="native" if args.native_only else "reference" if args.reference_only else "both"
    with core.local_directory(afs) as temp:
        modules=Path(temp).resolve()
        core.unpack(payload,modules)
        with patch.object(sys,"path",[str(modules),*sys.path]):
            execute(team,modules,out,mode,args.conservative,args.vision_welford)


if __name__=="__main__":
    if sys.argv[1:2]==["--inner"]:
        child(sys.argv[2:])
    else:
        main()
