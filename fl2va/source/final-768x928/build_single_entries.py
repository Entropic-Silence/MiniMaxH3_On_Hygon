"""Build deterministic account-specific single-file launchers for the frozen final overlay."""
import base64
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile


HERE = Path(__file__).resolve().parent
FILES = {
    "run_final_profile.py":"14ebea0553df3469fe7a3bb5a176389feaea65eb2f468031f4f7d88164a1f442",
    "install_final_shape.py":"e6c7a7c0b329a982de1792a762b8aeaccaeb477cb9b1062a945bdc25b944293e",
    "libh3_final_qkv.so":"9fb056c250052ee9271e1d9df70e3fe0a1081daea0ad97260b7f9c464da15f10",
    "final_visual_norm.py":"e8fe76451ffb3a399c2a586065bf70c1618b297dee38715f35f2fc19dd609984",
    "libh3_final_norm.so":"edad275bd866b417e30f336c081f5db4d460ebfa098bb9a918129c7b6eea0ce5",
}
ENTRIES = {"Entropic": "h3-final-768x928/hygon_final.py",
           "ljy060802": "duibudui-final-768x928/duibudui_final.py"}
R2_FILES = {**FILES, "run_final_profile.py":"d289114e4424b3b99c0f04d5ede0ac7a3db4cd5e0459c90db13185044f431200",
            "install_final_shape.py":"18e5b136a41b7feaa66cdd4997b9e97e98ec1280cabea4a32f2a75acbebe9f64"}
R2_ENTRIES = {team:filename.replace(".py","_r2.py") for team,filename in ENTRIES.items()}

LAUNCH = '''"""Eight-GPU MiniMax-H3 final launcher for TEAM_NAME. The verified overlay runs from node-local scratch."""
import base64
import hashlib
import io
import os
from pathlib import Path
import re
import runpy
import sys
import tempfile
import zipfile


ACCOUNT = TEAM_LITERAL
ARCHIVE_SHA = SHA_LITERAL
MEMBERS = FILES_LITERAL
ARCHIVE = (
DATA_LITERAL
)


def scratch():
    scheduler = bool(os.environ.get("IFAB_AFS_HOME") or os.environ.get("IFAB_OUTPUT_DIR"))
    if not scheduler:
        return tempfile.TemporaryDirectory(prefix="h3-final-entry-")
    reserved = [Path(os.environ[k]).resolve() for k in ("IFAB_AFS_HOME","IFAB_OUTPUT_DIR") if os.environ.get(k)]
    def unescape(t):
        return re.sub(r"\\\\([0-7]{3})", lambda m: chr(int(m[1],8)), t)
    mounts = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        a, b = line.split(" - ",1)
        fields = a.split()
        mounts.append((Path(unescape(fields[4])), Path(unescape(fields[3])), b.split()[0]))
    mounts.sort(key=lambda m:len(m[0].parts), reverse=True)
    local_fs = {"ext2","ext3","ext4","xfs","btrfs","zfs","tmpfs","ramfs","overlay"}
    candidates = [Path(os.environ[k]) for k in ("SLURM_TMPDIR","LOCAL_SCRATCH","IFAB_LOCAL_SCRATCH",
                  "IFAB_NODE_TMPDIR","TMPDIR") if os.environ.get(k)]
    candidates.extend([Path.cwd(), Path("/dev/shm"), Path("/tmp"), Path("/var/tmp")])
    for candidate in dict.fromkeys(candidates):
        location = candidate.resolve()
        mount = next((m for m in mounts if location.is_relative_to(m[0])),None)
        if not mount or mount[2] not in local_fs:
            continue
        physical = mount[1]/location.relative_to(mount[0])
        if any(location.is_relative_to(base) or physical.is_relative_to(base) for base in reserved):
            continue
        try:
            return tempfile.TemporaryDirectory(prefix="h3-final-entry-", dir=location)
        except OSError:
            continue
    raise OSError("No writable local filesystem for the final entry")


def unpack(root):
    blob = base64.b85decode(ARCHIVE)
    if hashlib.sha256(blob).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Embedded final overlay checksum differs")
    with zipfile.ZipFile(io.BytesIO(blob)) as pack:
        if sorted(pack.namelist()) != sorted(MEMBERS):
            raise ValueError("Unexpected embedded overlay members")
        for name, expected in MEMBERS.items():
            data = pack.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("Unexpected embedded file: " + name)
            with (root/name).open("xb") as stream:
                stream.write(data)


def main():
    # The inner CLI accepts positional account / mode arguments. Outer defaults
    # select this deployment's account even when both AFS package dirs exist.
    user_args = sys.argv[1:]
    if user_args[:1] == ["--inner"]:
        if len(user_args)>2 and user_args[1] not in ("--help","-h") and user_args[2]!=ACCOUNT:
            raise SystemExit("This entry belongs to " + ACCOUNT)
    elif "--team" not in user_args and not any(v.startswith("--team=") for v in user_args):
        user_args = ["--team", ACCOUNT, *user_args]
    else:
        for i,v in enumerate(user_args):
            if v == "--team" and (i+1 == len(user_args) or user_args[i+1]!=ACCOUNT) or (
                    v.startswith("--team=") and v.split("=",1)[1]!=ACCOUNT):
                raise SystemExit("This entry belongs to " + ACCOUNT)
    with scratch() as temp:
        root = Path(temp)
        unpack(root)
        entry = root/"run_final_profile.py"
        sys.argv = [str(entry),*user_args]
        runpy.run_path(str(entry),run_name="__main__")


if __name__ == "__main__":
    main()
'''


def build(source_dir=HERE, files=FILES, entries=ENTRIES, destination=HERE):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as pack:
        for name, expected in files.items():
            raw = (source_dir/name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("Frozen source changed: "+name)
            item = zipfile.ZipInfo(name, date_time=(2026,12,1,0,0,0))
            item.create_system=3
            item.external_attr=0o100600 << 16
            pack.writestr(item,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    blob=buffer.getvalue(); checksum=hashlib.sha256(blob).hexdigest()
    body=base64.b85encode(blob).decode()
    literals="\n".join("    b"+repr(body[i:i+104]) for i in range(0,len(body),104))
    records={}
    for account,relative in entries.items():
        path=destination/relative
        path.parent.mkdir(exist_ok=True)
        code=(LAUNCH.replace("TEAM_NAME",account).replace("TEAM_LITERAL",repr(account))
              .replace("SHA_LITERAL",repr(checksum)).replace("FILES_LITERAL",json.dumps(files,indent=4))
              .replace("DATA_LITERAL",literals))
        compile(code,str(path),"exec")
        data=code.encode()
        if len(data)>=1024*1024:
            raise ValueError("Entry exceeds the scheduler's per-file limit")
        path.write_bytes(data)
        records[account]={"path":relative,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}
    return {"archive_sha256":checksum,"embedded":files,"teams":records}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", choices=("r1","r2"), default="r2")
    revision = parser.parse_args().revision
    if revision == "r2":
        report = build(HERE,R2_FILES,R2_ENTRIES)
        manifest = HERE / "single-entry-manifest-r2.json"
    else:
        report = build(HERE/"release-history/r1",FILES,ENTRIES)
        manifest = HERE / "single-entry-manifest.json"
    manifest.write_bytes((json.dumps(report,indent=2)+"\n").encode())
    print(json.dumps(report["teams"],indent=2))
