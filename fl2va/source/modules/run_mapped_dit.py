"""Compare private file-backed DiT input shards with the existing 16-worker pinned staging path."""
import argparse
from functools import partial
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import runpy
import shutil
import sys
from textwrap import indent


def map_shard(path, size):
    import torch
    with open(path, "rb") as file:
        if os.fstat(file.fileno()).st_size != size:
            raise OSError(f"Shard size changed: {path}")
        mapped = mmap.mmap(file.fileno(), size, access=mmap.ACCESS_COPY)
    # frombuffer retains the mapping through the final tensor reference.
    try:
        if hasattr(mapped, "madvise"):
            mapped.madvise(mmap.MADV_WILLNEED)
        return torch.frombuffer(mapped, dtype=torch.uint8)
    except BaseException:
        mapped.close()
        raise


def audit_sources(cache, enabled):
    ranges = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        address, perms, offset, device, inode, *_ = line.split(maxsplit=5)
        if perms[0] == "r" and perms[-1] == "p" and int(inode) and int(offset, 16) == 0:
            start, end = (int(value, 16) for value in address.split("-"))
            major, minor = (int(value, 16) for value in device.split(":"))
            ranges[start] = (end, os.makedev(major, minor), int(inode))
    total = mapped = 0
    for path, (_, tensors) in cache.items():
        source = tensors.buffer
        start, size = source.data_ptr(), source.numel()
        stat = os.stat(path)
        if source.element_size() != 1 or not source.is_contiguous() or size != stat.st_size:
            raise ValueError(f"Unexpected staging buffer for {path}")
        end, dev, inode = ranges.get(start, (0, 0, 0))
        if (end >= start + size and dev == stat.st_dev and inode == stat.st_ino) != enabled:
            raise ValueError(f"Unexpected staging source for {path}")
        total += size
        if enabled:
            mapped += size
    record = dict(enabled=enabled, shards=len(cache), source_bytes=total, mapped_bytes=mapped)
    print("H3_DIT_MAPPED_SOURCE", json.dumps(record), flush=True)
    return record


def configure(package, enabled):
    utils = package / "modeling_utils.py"
    staging = package / "multimodal/_h3_staged_upload.py"
    helper = package / "_h3_mapped_dit_source.py"
    if helper.exists() or helper.is_symlink():
        raise FileExistsError(helper)
    src = utils.read_text()
    if enabled:
        begin = src.index("    buffer = torch.empty(size, dtype=torch.uint8)", src.index("def _read_safetensors("))
        end = src.index("    if pinned:", begin)
        read = src[begin:end]
        if "os.preadv(fd," not in read or "os.close(fd)" not in read:
            raise ValueError("Unexpected safetensors reader")
        src = (src[:begin] + "    if not pinned and os.path.basename(os.path.dirname(path)) == 'transformer':\n"
               "        from ._h3_mapped_dit_source import map_shard\n"
               "        buffer = map_shard(path, size)\n"
               "        view = memoryview(buffer.numpy())\n"
               "    else:\n" + indent(read, "    ") + src[end:])
    stage_src = staging.read_text()
    anchor = "    cache = residency.raw_cache\n"
    if stage_src.count(anchor) != 1:
        raise ValueError("Unexpected staged upload")
    stage_src = stage_src.replace(anchor, anchor + "    from .._h3_mapped_dit_source import audit_sources\n"
                                  f"    audit_sources(cache, {enabled!r})\n")
    for path, source in ((utils, src), (staging, stage_src)):
        compile(source, str(path), "exec")
    shutil.copyfile(__file__, helper)
    if enabled:
        utils.write_bytes(src.encode())
    staging.write_bytes(stage_src.encode())


def install(tree, base, enabled, case):
    import run_combined_blocks
    run_combined_blocks.install(tree, base, case, True)
    configure(tree / "attention-identity-default-v1/python/infinilm", enabled)


def coverage(log, arm, case):
    import run_combined_blocks
    result = run_combined_blocks.read_dispatch(log, case, True)
    source, = map(json.loads, re.findall(r"^H3_DIT_MAPPED_SOURCE (.+)$", log, re.M))
    staging, = map(json.loads, re.findall(r"^H3_DIT_STAGING (.+)$", log, re.M))
    total = 66280504216
    if source != dict(enabled=arm == "B", shards=14, source_bytes=total, mapped_bytes=total if arm == "B" else 0):
        raise ValueError("Incomplete DiT source mapping")
    expected = dict(workers=16, shards=14, capacity=4933368232, copied=total, payload=66280430080, independent=0)
    if any(staging[key] != value for key, value in expected.items()):
        raise ValueError("Unexpected DiT upload coverage")
    events = [row for row in map(json.loads, re.findall(r"^\[h3\.residency\] (\{.*\})$", log, re.M))
              if Path(row.get("path", "")).name == "transformer"]
    cache, = (row for row in events if row["event"] == "host_cache")
    load, = (row for row in events if row["event"] == "load")
    if cache["bytes"] != expected["payload"] or load["devices"] != list(range(8)) or load["path"] != cache["path"]:
        raise ValueError("Unexpected checkpoint or device list for the timed DiT load")
    times = dict(host_cache=cache["seconds"], load=load["seconds"],
                 copy=staging["copy_seconds"], drain=staging["drain_seconds"])
    if not all(math.isfinite(t) and t >= 0 for t in times.values()) or times["load"] <= 0:
        raise ValueError("Invalid DiT loading timings")
    return dict(**result, dit_mapped_source=source, shard_staging=staging, dit_load_seconds=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--case", choices=("pod", "historical"), default="pod")
    args, sys.argv[1:] = parser.parse_known_args()
    afs = Path(os.environ["IFAB_AFS_HOME"])
    sys.path[1:1] = [str(afs / name) for name in ("h3-fl2va-sequence-release", "h3-historical-qkv-blas",
        "h3-sequence-graph", "h3-resident-graph-native", "h3-graph-setup-schedule", "h3-dit-shard-prefetch")]
    harness = afs / "h3-historical-qkv-blas/run_tile_streams.py"
    if hashlib.sha256(harness.read_bytes()).hexdigest() != "5490dbf1c6986d34a48f3fe12a394dd2bd712e0f0353d9da9a4125371efb6f14":
        raise ValueError("Unexpected native comparison harness")
    runpy.run_path(str(harness))["main"](partial(install, enabled=True, case=args.case),
        partial(coverage, case=args.case), control_install=partial(install, enabled=False, case=args.case), case=args.case)
