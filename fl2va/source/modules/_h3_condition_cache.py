"""Instance-local safetensors cache for the live H3 condition encoder."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from infinilm.modeling_utils import _SAFETENSORS_DTYPES, _WEIGHT_REMAPPER


def live_keys(engine):
    cfg = engine.hf_config
    layers = cfg.get("condition_encoder_num_hidden_layers")
    depth = cfg.get("text_config", {}).get("num_hidden_layers")
    if (cfg.get("model_type") != "qwen3_vl" or _WEIGHT_REMAPPER.get("qwen3_vl") is not None
            or not all(cfg.get(k) for k in
                       ("condition_encoder_mode", "load_only_model_keys", "condition_encoder_skip_final_norm"))
            or type(layers) is not int or type(depth) is not int or not 0 < layers < depth):
        return None
    return frozenset(engine.state_dict_keyname())


def _read_at(fd, view, offset):
    while view:
        count = os.preadv(fd, [view], offset)
        if count <= 0:
            raise OSError(f"Short checkpoint read at {offset}")
        offset += count
        view = view[count:]


def _file_id(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _shard(path, indexed, required, pinned):
    # Validate dtype, dimensions and all offsets (including skipped keys) with
    # safetensors. Copy the selected bytes into independently owned CPU storage.
    with path.open("rb", buffering=0) as file:
        fd = file.fileno()
        identity = _file_id(os.fstat(fd))
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != indexed:
                raise ValueError(f"Shard contents differ from index: {path}")
            metadata = handle.metadata()
        prefix = bytearray(8)
        _read_at(fd, memoryview(prefix), 0)
        size = int.from_bytes(prefix, "little")
        if not 0 < size <= min(100_000_000, identity[2]-8):
            raise ValueError(f"Invalid safetensors header length in {path}")
        header = bytearray(size)
        _read_at(fd, memoryview(header), 8)
        table = json.loads(header)
        tensors, blocks = {}, []
        for name in sorted(required, key=lambda k:table[k]["data_offsets"][0]):
            info = table[name]
            start, end = info["data_offsets"]
            opts = dict(dtype=_SAFETENSORS_DTYPES[info["dtype"]], device="cpu")
            try:
                tensor = torch.empty(info["shape"], pin_memory=pinned, **opts)
            except torch.OutOfMemoryError:
                if not pinned:
                    raise
                tensor = torch.empty(info["shape"], **opts)
            if tensor.numel()*tensor.element_size() != end-start:
                raise ValueError(f"Wrong payload length for {name} in {path}")
            tensors[name] = tensor
            view = memoryview(tensor.reshape(-1).view(torch.uint8).numpy())
            for pos in range(0, end-start, 64 << 20):
                blocks.append((view[pos:pos+(64 << 20)], 8+size+start+pos))
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda args: _read_at(fd, *args), blocks))
        if _file_id(os.fstat(fd)) != identity or _file_id(path.stat()) != identity:
            raise OSError(f"Checkpoint changed while reading {path}")
    return metadata, tensors


def read_condition_cache(model_path, required, pinned):
    """Return None when loading requires missing-key or unindexed checkpoint handling."""
    index = Path(model_path) / "model.safetensors.index.json"
    if not required or not index.is_file():
        return None
    weight_map = json.loads(index.read_bytes())["weight_map"]
    if not required.issubset(weight_map):
        return None
    members = defaultdict(set)
    for name, shard in weight_map.items():
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            return None
        members[shard].add(name)
    files = [(index.parent / shard, names) for shard,names in sorted(members.items())]
    paths = [os.path.realpath(path) for path,_ in files]
    if len(set(paths)) != len(paths):
        return None

    def read(item):
        path, names = item
        return _shard(path, names, required & names, pinned)

    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(zip(paths, pool.map(read, files)))
