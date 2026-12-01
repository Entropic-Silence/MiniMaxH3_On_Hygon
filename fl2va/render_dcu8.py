"""Run the public MiniMax-H3 eight-GPU release with its bundled platform dependencies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    lock = json.loads((ROOT/"runtime-lock.json").read_bytes())
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--verified-r2",action="store_true",help="Replay the archived r2 example using its original input.")
    p.add_argument("--verify-assets",action="store_true",help="Verify local runtime files and stop before model loading.")
    p.add_argument("--model",type=Path,help="MiniMax-H3 weights directory on the compute node.")
    p.add_argument("--output",type=Path,help="Output directory for this run.")
    options, extra = p.parse_known_args()
    for path, expected in lock["files"].items():
        full = ROOT/path
        if not full.is_file() or full.stat().st_size != expected["bytes"] or checksum(full) != expected["sha256"]:
            raise ValueError(f"File differs from runtime-lock.json: {full}")
    print(f"Verified {len(lock['files'])} files for {lock['account']}.",flush=True)
    if options.verify_assets:
        return
    entry = ROOT/lock["entries"]["r2" if options.verified_r2 else "default"]
    env = dict(os.environ, IFAB_AFS_HOME=str(ROOT/"afs"))
    if options.model:
        env["IFAB_SHARED_MODELS"] = str(options.model.resolve(strict=True))
    out = options.output or os.environ.get("IFAB_OUTPUT_DIR")
    if out:
        output = Path(out).resolve()
        output.mkdir(exist_ok=True,parents=True)
    else:
        from tempfile import mkdtemp
        parent = Path.cwd()/"outputs"
        parent.mkdir(exist_ok=True)
        output = Path(mkdtemp(prefix="fl2va-",dir=parent)).resolve()
    if (output/"result.json").exists():
        raise FileExistsError(f"Choose a new output directory. An existing result is at {output/'result.json'}")
    env["IFAB_OUTPUT_DIR"]=str(output)
    print(f"Output directory: {output}",flush=True)
    # The public checkout supplies all AFS inputs. Temporary decoded weights use local scratch.
    with TemporaryDirectory(prefix="h3-public-run-",dir=env.get("SLURM_TMPDIR") or None) as scratch:
        env.setdefault("SLURM_TMPDIR",scratch)
        subprocess.run([sys.executable,str(entry),*extra],env=env,cwd=scratch,check=True)


if __name__ == "__main__":
    main()
