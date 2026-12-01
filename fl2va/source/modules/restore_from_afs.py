"""Restore the 17 archived inputs and preliminary runtime within the current job."""

import argparse
from contextlib import closing, contextmanager
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile


PARTS = (
    ("h3-preliminary-01.zip", 124780676, "4c9d6d3b7ddb21408bbfabb7506ac498c07a4f4971403dc9afaa5d87bdec8635"),
    ("h3-preliminary-02.zip", 124780676, "883c53480b0dea94c6dd5134ae7dbdb67037705e42c2ec97c12557c98ca682ba"),
    ("h3-preliminary-03.zip", 124780676, "1056d146214dea49f3830672500f8f3ecf711138887998a731d8b9d3db61947b"),
    ("h3-preliminary-04.zip", 39620740, "0e64db326e37729d0d5fb45e326028f7a41e67c0a199b5ba12c9dd43e5ed8c83"),
)
PIECE_BYTES = 8 << 20


def has_size(path, expected):
    try:
        return path.is_file() and path.stat().st_size == expected
    except FileNotFoundError:
        return False


def small_pieces(folder, name, size):
    paths = []
    for index, offset in enumerate(range(0, size, PIECE_BYTES), start=1):
        filename = f"{name}.part{index:02d}"
        length = min(PIECE_BYTES, size - offset)
        for parent in (folder, folder / "upload-parts"):
            path = parent / filename
            if has_size(path, length):
                paths.append((path, length))
                break
        else:
            raise FileNotFoundError(f"missing or incomplete {filename} ({length} bytes)")
    return paths


def private_upload_dir(allow_incomplete=False):
    roots = []
    if os.environ.get("IFAB_AFS_HOME"):
        roots.append(Path(os.environ["IFAB_AFS_HOME"]))
    output = os.environ.get("IFAB_OUTPUT_DIR")
    if output and Path(output).parent.name == "outputs":
        roots.append(Path(output).parent.parent)
    missing = []
    partial = None
    for root in dict.fromkeys(roots):
        for folder in (root / "first-stage", root / "files/first-stage"):
            try:
                if allow_incomplete and partial is None and folder.is_dir():
                    partial = folder
                for name, size, _ in PARTS:
                    if not has_size(folder / name, size):
                        small_pieces(folder, name, size)
            except OSError as exc:
                missing.append(f"{folder}: {exc}")
                continue
            return folder
    if partial is not None:
        return partial
    raise FileNotFoundError("Private first-stage uploads unavailable: " + " | ".join(missing))


def check_zip(folder, name, size, expected):
    """Read one logical ZIP once, including split uploads, without creating a ZIP on disk."""
    whole = folder / name
    pieces = [(whole, size)] if has_size(whole, size) else small_pieces(folder, name, size)
    digest = hashlib.sha256()
    for path, length in pieces:
        n = 0
        with path.open("rb") as src:
            for buf in iter(lambda: src.read(4 << 20), b""):
                n += len(buf)
                digest.update(buf)
        if n != length:
            raise ValueError(f"{path.name}: expected {length} bytes, read {n}")
    actual = digest.hexdigest()
    return {"matched": actual == expected, "sha256": actual, "expected_sha256": expected,
            "bytes": size, "source_files": [p.name for p, _ in pieces]}


@contextmanager
def verified_zip(folder, name, size, expected, local):
    whole = folder / name
    if has_size(whole, size):
        with whole.open("rb") as fp:
            digest = hashlib.sha256()
            for buf in iter(lambda: fp.read(4 << 20), b""):
                digest.update(buf)
            if digest.hexdigest() == expected:
                fp.seek(0)
                yield fp
                return
            print(f"SHA256 mismatch in {name}; checking its small pieces", flush=True)
    pieces = small_pieces(folder, name, size)
    # 'local' is the verified node scratch directory. Closing the file releases
    # this one reconstructed ZIP before opening the next.
    with tempfile.TemporaryFile(dir=local) as fp:
        digest = hashlib.sha256()
        for path, length in pieces:
            start = fp.tell()
            with path.open("rb") as src:
                for buf in iter(lambda: src.read(1 << 20), b""):
                    digest.update(buf)
                    fp.write(buf)
            if fp.tell() - start != length:
                raise ValueError(f"size changed during read: {path.name}")
        if fp.tell() != size or digest.hexdigest() != expected:
            raise ValueError(f"reassembled ZIP size/SHA256 mismatch: {name}")
        fp.seek(0)
        yield fp


def part_stream(folder, local):
    for name, size, expected in PARTS:
        with verified_zip(folder, name, size, expected, local) as fp:
            with zipfile.ZipFile(fp) as zip_file, zip_file.open("runtime.tar.chunk") as chunk:
                yield from iter(lambda: chunk.read(1 << 20), b"")


class Stream(io.RawIOBase):
    def __init__(self, chunks):
        self.chunks = chunks
        self.remaining = memoryview(b"")

    def readable(self):
        return True

    def readinto(self, dest):
        if not self.remaining:
            self.remaining = memoryview(next(self.chunks, b""))
        n = min(len(dest), len(self.remaining))
        dest[:n] = self.remaining[:n]
        self.remaining = self.remaining[n:]
        return n


def unpack_inputs(folder, stage):
    seen = set()
    with closing(part_stream(folder, stage)) as chunks, io.BufferedReader(Stream(chunks)) as data:
        with tarfile.open(fileobj=data, mode="r|", bufsize=1 << 20) as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if not member.isfile() or path.is_absolute() or ".." in path.parts or path in seen:
                    raise ValueError(f"invalid payload member: {member.name}")
                seen.add(path)
                dest = stage / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out, length=1 << 20)
        while data.read(1 << 20):
            pass
    if len(seen) != 17:
        raise ValueError(f"expected 17 archived files; got {len(seen)}")


def scratch_directory(parent=None):
    # At most 414 MB of staged tar members + one temporary 125 MB ZIP coexist.
    # ZIPs are closed before the 3,410,255,872-byte restored tree is created.
    needed = 4 * 1024**3
    reserved = [Path(os.environ[k]).resolve() for k in ("IFAB_AFS_HOME", "IFAB_OUTPUT_DIR")
                if os.environ.get(k)]
    if os.environ.get("IFAB_OUTPUT_DIR"):
        output = Path(os.environ["IFAB_OUTPUT_DIR"]).resolve()
        if output.parent.name == "outputs":
            reserved.append(output.parent.parent)
    # Reject shared filesystem aliases as well as the account's named paths.
    def unescape(text):
        return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), text)
    mounts = []
    for line in Path("/proc/self/mountinfo").read_text(encoding="utf-8", errors="replace").splitlines():
        fields, device = line.split(" - ", 1)
        words = fields.split()
        mounts.append((Path(unescape(words[4])), unescape(words[3]), device.split()[0]))
    mounts.sort(key=lambda item: len(item[0].parts), reverse=True)
    shared_types = {"afs", "ceph", "cifs", "nfs", "nfs4", "lustre", "gpfs", "beegfs", "pvfs2", "9p", "virtiofs"}
    if parent is not None:
        candidates = [Path(parent)]
    else:
        candidates = [Path(os.environ[k]) for k in ("SLURM_TMPDIR", "LOCAL_SCRATCH", "TMPDIR") if os.environ.get(k)]
        candidates += [Path.cwd(), Path("/tmp"), Path("/var/tmp"), Path("/dev/shm")]
    failures = []
    for candidate in dict.fromkeys(candidates):
        try:
            path = candidate.resolve(strict=True)
            mount, backing, fs = next(item for item in mounts if path.is_relative_to(item[0]))
            if (any(path.is_relative_to(p) for p in reserved) or fs in shared_types or fs.startswith("fuse.")
                    or any(Path(backing).is_relative_to(p) for p in reserved)):
                raise ValueError(f"shared storage or job output ({mount}, {fs})")
            free = shutil.disk_usage(path).free
            if free < needed:
                raise ValueError(f"{free} available bytes; need {needed}")
            return Path(tempfile.mkdtemp(prefix="h3-first-stage-", dir=path))
        except (OSError, ValueError) as exc:
            failures.append(f"{candidate}: {exc}")
    raise RuntimeError("No writable node-local scratch space: " + " | ".join(failures))


def restore_from_afs(source=None, work_parent=None, *, platform_runtime=False):
    source = Path(source) if source else private_upload_dir()
    work = scratch_directory(work_parent)
    root = work / "h3"
    try:
        with tempfile.TemporaryDirectory(prefix="inputs-", dir=work) as temporary:
            stage = Path(temporary)
            print(f"Verifying and extracting 4 ZIP files from {source}", flush=True)
            unpack_inputs(source, stage)
            launchers = stage / "semifinal-20261126"
            tool = launchers / "initial-runtime/restore_runtime.py"
            if platform_runtime:
                # This destination belongs only to this invocation. Restore in place
                # because the node can split nested scratch paths across mounts.
                helper = Path(__file__).with_name("restore_runtime.py")
                if not helper.is_file():
                    helper = Path(__file__).resolve().parent.parent / "initial-runtime/restore_runtime.py"
                spec = importlib.util.spec_from_file_location("preliminary_restore_runtime", helper)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                root.mkdir()
                module.restore(stage, root, root)
            else:
                subprocess.run([sys.executable, "-B", str(tool), "--workspace", str(stage),
                                "--dest", str(root)], check=True)
            for filename in ("reproduce_preliminary.py", "verify_pod_video.py"):
                shutil.copyfile(launchers / filename, work / filename)
    except BaseException:
        shutil.rmtree(work)
        raise
    return {"work": str(work.resolve()), "restored_root": str(root.resolve()),
            "receipt": str((root / "restore-receipt.json").resolve()),
            "run_entry": str((work / "reproduce_preliminary.py").resolve()),
            "activation": str((root / "activate-portable.sh").resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="private AFS first-stage folder with ZIPs or their small pieces")
    parser.add_argument("--work-parent", type=Path, help="existing writable local job workspace")
    args = parser.parse_args()
    result = restore_from_afs(args.source, args.work_parent)
    print(json.dumps(result, indent=2), flush=True)
    if os.environ.get("IFAB_OUTPUT_DIR"):
        report = Path(os.environ["IFAB_OUTPUT_DIR"]) / "first-stage-restored.json"
        report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
