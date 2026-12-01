"""Build the final launchers with the original images from the organizer's documents."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import tempfile


HERE = Path(__file__).resolve().parent
R2 = HERE.parents[1] / "semifinal-20261128/final-768x928"
IMAGES = {
    "template": ("final-template.png", "b97c3487ca35da0c803fba3787cf2b7f936d3d4595548ae5b7b576c19934be54"),
    "guide": ("pod-guide.jpeg", "1e71abf29876f248088a11211a350ed3d26a0c68aa34f6e45738771eb2d45a22"),
}


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Unexpected r2 source at {before!r}")
    return text.replace(before, after)


def driver(source):
    original_image = 'IMAGE = "c053d4ac8eeb7cf2e96c775b6d073a4f51e5bc64af6a8946be664c876c277427"'
    selection = f"""INPUTS = {IMAGES!r}
INPUT_ENV = "MINIMAX_FINAL_INPUT_SOURCE"


def input_record():
    return INPUTS[os.environ.get(INPUT_ENV, "template")]


def input_file():
    filename, expected = input_record()
    afs = Path(os.environ["IFAB_AFS_HOME"])
    path = afs / "minimax-final-inputs" / filename
    if sha(path) != expected:
        raise ValueError(f"Official first-frame checksum differs: {{path}}")
    return path.resolve()
"""
    text = replace_once(source, original_image, selection)
    text = replace_once(text, 'image_sha256=IMAGE', 'image_sha256=input_record()[1]')
    # replay's restore check authenticates the historical base. The separately
    # supplied first frame has its own seal at the point it is read by inference.
    anchor = "    for before, after in changes:"
    text = replace_once(text, anchor,
        """    changes.append(('require(image and digest(image)==IMAGE,', 
                    'require(image and digest(image)==' + repr(input_record()[1]) + ',')) 
""" + anchor)
    text = replace_once(text, 'str(opts.tree/"assets/first_frame.png")', 'str(input_file())')
    text = replace_once(text, 'str(tree/"assets/first_frame.png")', 'str(input_file())')
    anchor = '    p.add_argument("--team",choices=TEAMS)'
    text = replace_once(text, anchor, anchor + '\n    p.add_argument("--input-source",choices=INPUTS,default="template")')
    anchor = '    args=p.parse_args()'
    text = replace_once(text, anchor, anchor + '\n    os.environ[INPUT_ENV] = args.input_source\n    input_file()')
    compile(text, "run_final_profile.py", "exec")
    return text


def build(base=R2, dest=HERE):
    builder = runpy.run_path(str(base / "build_single_entries.py"))
    pins = dict(builder["R2_FILES"])
    teams = {"Entropic": "hygon_final_fl2va.py", "ljy060802": "duibudui_render_fl2va.py"}
    dest.mkdir(parents=True, exist_ok=True)
    for name, expected in IMAGES.values():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(name)
    with tempfile.TemporaryDirectory() as tmp:
        sources = Path(tmp)
        for name, pin in pins.items():
            raw = (base / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != pin:
                raise ValueError(name)
            (sources / name).write_bytes(raw)
        path = sources / "run_final_profile.py"
        path.write_bytes(driver(path.read_text(encoding="utf8")).encode("utf8"))
        pins[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        shutil.copyfile(path, dest / path.name)
        manifest = builder["build"](sources, pins, teams, dest)
    manifest["inputs"] = IMAGES
    (dest / "official-entries.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode())
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=R2)
    p.add_argument("--dest", type=Path, default=HERE)
    opts = p.parse_args()
    print(json.dumps(build(opts.base, opts.dest)["teams"], indent=2))
