"""Load the Qwen encoder's selected CPU tensors from private checkpoint mappings."""
import json
import os
from pathlib import Path
import shutil


def mapped_shard(path, indexed, required):
    from safetensors import safe_open
    from ._h3_condition_cache import _file_id

    identity = _file_id(path.stat())
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != indexed:
            raise ValueError(f"Shard contents differ from index: {path}")
        metadata = handle.metadata()
        names = handle.offset_keys() if hasattr(handle, "offset_keys") else handle.keys()
        tensors = {key: handle.get_tensor(key) for key in names if key in required}
    if _file_id(path.stat()) != identity:
        raise OSError(f"Checkpoint changed while mapping {path}")
    return metadata, tensors


def verify_mappings(cache):
    """Match each nonempty tensor's full byte range to its own checkpoint inode."""
    ranges_by_file = {}
    identities = {}
    for path in cache:
        stat = os.stat(path)
        identities[path] = (stat.st_dev, stat.st_ino)
        ranges_by_file[identities[path]] = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        address, perms, _, device, inode, *_ = line.split(maxsplit=5)
        major, minor = (int(part, 16) for part in device.split(":"))
        spans = ranges_by_file.get((os.makedev(major, minor), int(inode)))
        if spans is not None and perms.startswith("r") and perms.endswith("p"):
            spans.append(tuple(int(part, 16) for part in address.split("-")))
    keys = total = 0
    for path, (_, tensors) in cache.items():
        spans = ranges_by_file[identities[path]]
        for name, tensor in tensors.items():
            size = tensor.numel() * tensor.element_size()
            ptr = tensor.data_ptr()
            if (tensor.device.type != "cpu" or not tensor.is_contiguous() or
                    (size and not any(lo <= ptr and ptr + size <= hi for lo, hi in spans))):
                raise ValueError(f"Expected private file-backed storage for {name} in {path}")
            total += size
            keys += 1
    print("H3_QWEN_MAPPED", json.dumps(dict(keys=keys, file_backed_bytes=total, shards=len(cache))), flush=True)
    return cache


def coverage(log, selected):
    events = [json.loads(line.removeprefix("H3_QWEN_MAPPED ")) for line in log.splitlines()
              if line.startswith("H3_QWEN_MAPPED ")]
    expected = dict(keys=selected["keys"], file_backed_bytes=selected["bytes"], shards=14)
    if events != [expected]:
        raise ValueError(f"Expected the mapped MiniMax-H3 checkpoint, observed {events!r}")
    return events[0]


def install(tree):
    """Install into a freshly restored replay's Python package."""
    from run_native import SOURCES, digest

    folder = tree / "attention-identity-default-v1/python/infinilm/multimodal"
    cache = folder / "_h3_condition_cache.py"
    helper = folder / "_h3_mapped_condition.py"
    if (not cache.resolve().is_relative_to(tree) or cache.is_symlink() or
            digest(cache) != SOURCES[cache.name] or helper.exists() or helper.is_symlink()):
        raise ValueError("Unexpected source or destination for the mapped Qwen reader")
    source = cache.read_text(encoding="utf-8")
    edits = {
        "from collections import defaultdict":
            "from ._h3_mapped_condition import mapped_shard, verify_mappings\nfrom collections import defaultdict",
        "return _shard(path, names, required & names, pinned)":
            "return mapped_shard(path, names, required & names)",
        "return dict(zip(paths, pool.map(read, files)))":
            "return verify_mappings(dict(zip(paths, pool.map(read, files))))",
    }
    for before, after in edits.items():
        if source.count(before) != 1:
            raise ValueError(f"Unexpected selective-reader source around {before!r}")
        source = source.replace(before, after)
    compile(source, str(cache), "exec")
    shutil.copyfile(__file__, helper)
    cache.write_bytes(source.encode())
    return {p.name: digest(p) for p in (helper, cache)}
