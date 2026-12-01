"""Restore the archived preliminary runtime on Linux into a new, movable directory."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile


HERE = Path(__file__).resolve().parent
AFS = "/public/home/aclsylqidf/infinifabric-users/users/8e87883da5d54762aaefa82f6dc8eb74/h3"
SEALED_ENV = "0f85e31940520dfffb2b0089386503f814e5794b963abe2d7cd624fa6355c54f"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def staging_files(workspace):
    """Source and destination paths relative to their respective workspaces."""
    base = "semifinal-20261126"
    inventory = f"{base}/preliminary-runtime-manifest.json"
    m = json.loads((workspace / inventory).read_text(encoding="utf-8"))
    archives = next(s for s in m["source_options"] if s["id"] == "local_archives")
    records = [a["source"] for a in m["sealed_artifacts"]] + [
        archives["native_base"], archives["python_dependencies"], m["seal_record"], m["input_image"]]
    unchanged = {item["local_path"] for item in records} | {
        inventory, f"{base}/reproduce_preliminary.py", f"{base}/initial-runtime/restore_runtime.py",
        f"{base}/initial-runtime/test_restored_runtime.py"}
    mapping = [(p, p) for p in sorted(unchanged)]
    validator = f"{base}/verify_pod_video.py"
    original = "release-20261109/team-hg/verify_pod_video.py"
    mapping.append((original if (workspace / original).is_file() else validator, validator))
    for src, dst in mapping:
        if not (workspace / src).is_file():
            raise FileNotFoundError(workspace / src)
    return mapping


def extract(archive, destination, select=lambda name: True):
    with tarfile.open(archive, "r|*") as stream:
        for member in stream:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts or member.issym() or member.islnk():
                raise ValueError(f"unexpected archive path {name}")
            if not select(name):
                continue
            target = destination / name
            if member.isdir() or name == PurePosixPath("."):
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(member) as source, target.open("wb") as result:
                    shutil.copyfileobj(source, result, 1 << 20)
                target.chmod(member.mode & 0o777)
            else:
                raise ValueError(f"non-file archive member {name}")


def write_activation(root):
    # Preserve the sealed shell file verbatim. Copy its two scripts' commands
    # into a separate relocatable entry, keeping LD_LIBRARY_PATH ordering intact.
    outer = (root / "env-owned.sh").read_text(encoding="utf-8")
    base = (root / "env.sh").read_text(encoding="utf-8")
    include = f'source "{AFS}/env.sh"'
    if outer.splitlines()[0] != include or "source /opt/dtk/env.sh" not in base:
        raise ValueError("unexpected archived environment")
    body = outer.replace(include, base.rstrip("\n"), 1)
    body = body.replace(AFS, '${H3_RESTORED_ROOT}').replace("source /opt/dtk/env.sh", 'source "${H3_DTK_ENV:-/opt/dtk/env.sh}"')
    # The base's original assignments are unquoted, so quote their relocated paths.
    body = body.replace('=${H3_RESTORED_ROOT}', '="${H3_RESTORED_ROOT}"')
    activation = root / "activate-portable.sh"
    activation.write_text(
        '#!/usr/bin/env bash\n'
        'H3_RESTORED_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || return 1\n'
        '_h3_python_tail=${PYTHONPATH-}\n'
        'if [[ ! -r "${H3_DTK_ENV:-/opt/dtk/env.sh}" ]]; then echo "Missing DTK environment" >&2; return 1; fi\n'
        + body
        + '\nexport PYTHONPATH="$PYTHONPATH${_h3_python_tail:+:$_h3_python_tail}"\n'
        + 'unset _h3_python_tail\n'
    )
    return activation


def restore(workspace, destination, root):
    manifest = json.loads((workspace / "semifinal-20261126/preliminary-runtime-manifest.json").read_text(encoding="utf-8"))
    sealed = {a["id"]: a for a in manifest["sealed_artifacts"]}
    archives = {}

    def verified(record):
        path = workspace / record["local_path"]
        if record["local_path"] not in archives:
            if path.stat().st_size != record["bytes"] or sha(path) != record["sha256"]:
                raise ValueError(f"local archive or source differs: {path}")
            archives[record["local_path"]] = record["sha256"]
        return path

    def target(label):
        return root / PurePosixPath(sealed[label]["container_path"]).relative_to(AFS)

    inventory = next(v for v in manifest["source_options"] if v["id"] == "local_archives")
    # Install old binaries first and overlay the archived final source, preserving
    # binaries that the source archive does not contain.
    extract(verified(inventory["native_base"]), root)
    extract(verified(sealed["source_tree"]["source"]), root)
    extract(verified(inventory["python_dependencies"]), root)
    extract(verified(sealed["flash"]["source"]), root / "pylib")
    overlay = root / "attention-identity-default-v1"
    extract(verified(sealed["lm"]["source"]), overlay, lambda name: name.parts[:1] == ("python",))
    for label in ("op", "core", "dense_attention"):
        record = sealed[label]["source"]
        member = PurePosixPath(record["archive_member"])
        # Extract the specified archive member to a staging subdirectory to handle
        # the historical rebuilt.so -> libh3_dense_attention.so rename.
        with tempfile.TemporaryDirectory(dir=root) as staging:
            extract(verified(record), Path(staging), lambda name: name == member)
            target(label).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(staging) / member, target(label))
    for label in ("python_defaults", "sealed_environment"):
        shutil.copyfile(verified(sealed[label]["source"]), target(label))
    assert sha(target("sealed_environment")) == SEALED_ENV
    seal_file = root / "diagnostics/attention-identity-default-seal-v1.json"
    seal_file.parent.mkdir(exist_ok=True)
    shutil.copyfile(verified(manifest["seal_record"]), seal_file)
    image = root / "assets/first_frame.png"
    image.parent.mkdir(exist_ok=True)
    shutil.copyfile(verified(manifest["input_image"]), image)

    entrypoint = root / "h3-extreme/InfiniLM/examples/minimax_h3.py"
    files = []
    for k in ("core", "lm", "op", "flash", "dense_attention", "python_defaults", "sealed_environment", "entrypoint"):
        expected = sealed[k]["sha256"] if k in sealed else "c3c81d471ffbb1fb35fa4ae6077c1bf380a31e26650a9fc7274532d2e18207f7"
        path = target(k) if k in sealed else entrypoint
        actual = sha(path)
        if actual != expected:
            raise ValueError(f"restored {k} differs from its original: {path}")
        files.append(dict(id=k, path=path.relative_to(root).as_posix(), bytes=path.stat().st_size, sha256=actual))

    for dirname in ("tmp-shared-v1", "cache-shared-v1/triton", "cache/tmp", "cache/triton-afs-v1"):
        (root / dirname).mkdir(parents=True, exist_ok=True)
    activation = write_activation(root)
    receipt = dict(schema_version=1, seal_sha256=sha(seal_file), activation_sha256=sha(activation),
                   archives=archives, artifacts=files, image_sha256=sha(image))
    (root / "restore-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if root != destination:
        root.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dest", type=Path, help="new directory; its parent must exist on Linux")
    action.add_argument("--list-inputs", action="store_true", help="print minimal source<TAB>destination paths for staging")
    parser.add_argument("--workspace", type=Path, default=HERE.parents[1], help="Hygon-MiniMaxH3 directory")
    args = parser.parse_args()
    if args.list_inputs:
        for src, dst in staging_files(args.workspace):
            print(f"{src}\t{dst}")
        return
    dest = args.dest.absolute()
    if os.name != "posix" or dest.exists() or dest.is_symlink():
        parser.error("use Linux and a new destination")
    staging = Path(tempfile.mkdtemp(prefix=".restore-h3-", dir=dest.parent))
    try:
        restore(args.workspace, dest, staging)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(dest / "restore-receipt.json")


if __name__ == "__main__":
    main()
