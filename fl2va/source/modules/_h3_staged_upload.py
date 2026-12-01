"""Upload a single-use eight-rank DiT checkpoint through one pinned CPU shard."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time

import torch


def _copy(source, destination, pool, workers):
    src, dst = source.numpy(), destination.numpy()
    pages = (src.size + 4095) // 4096
    stride = max(1, (pages + workers - 1) // workers) * 4096

    def copy_range(start):
        dst[start:start + stride] = src[start:start + stride]

    for _ in pool.map(copy_range, range(0, src.size, stride)):
        pass


def _stage_views(stage, source, tensors):
    views = {}
    payload = independent = 0
    for name, tensor in tensors.items():
        length = tensor.numel() * tensor.element_size()
        offset = tensor.data_ptr() - source.data_ptr()
        if length and 0 <= offset <= source.numel() - length and tensor.is_contiguous():
            views[name] = stage[offset:offset + length].view(tensor.dtype).view(tensor.shape)
            payload += length
        else:
            # The safetensors reader clones payloads that need alignment.
            views[name] = tensor
            independent += length
    return views, payload, independent


def _synchronize(devices):
    error = None
    for device in devices:
        try:
            torch.cuda.synchronize(device)
        except RuntimeError as exc:
            error = exc
    if error is not None:
        raise error


def _try_slot(cache, available):
    sources = [getattr(tensors, "buffer", None) for _, tensors in cache.values()]
    if any(s is None or s.device.type != "cpu" or s.dtype != torch.uint8
           or s.ndim != 1 or not s.is_contiguous() for s in sources):
        return None, "unsupported shard layout"
    capacity = max(s.numel() for s in sources)
    # The pinned allocator can round a request up to the next power of two.
    if capacity == 0 or available is None or available < 1 << (capacity - 1).bit_length():
        return None, "host memory headroom"
    try:
        stage = torch.empty(capacity, dtype=torch.uint8, device="cpu", pin_memory=True)
    except (MemoryError, torch.OutOfMemoryError):
        return None, "pinned allocation exhausted"
    except RuntimeError as exc:
        if any(term in str(exc).lower() for term in ("out of memory", "cannot allocate memory", "pin_memory allocator")):
            return None, "pinned allocation unavailable"
        raise
    if not stage.is_pinned():
        return None, "pageable allocation"
    return stage, None


def try_upload(residency, load, available, workers):
    if (residency.keep_host_cache or not residency.load_weights or not residency.raw_cache
            or len(residency.devices) != 8 or os.path.basename(residency.path) != "transformer"
            or residency.engine.hf_config.get("model_type") != "minimax_h3"):
        return False

    cache = residency.raw_cache
    stage, reason = _try_slot(cache, available())
    if stage is None:
        print("H3_DIT_STAGING_FALLBACK", json.dumps({"reason": reason}), flush=True)
        return False

    devices = sorted(residency.devices)
    stats = dict(shards=0, workers=workers, capacity=stage.numel(), copied=0, payload=0,
                 independent=0, copy_seconds=0.0, drain_seconds=0.0)
    pending = False

    def drain():
        nonlocal pending
        if pending:
            start = time.perf_counter()
            _synchronize(devices)
            stats["drain_seconds"] += time.perf_counter() - start
            pending = False

    with ThreadPoolExecutor(max_workers=workers) as pool:
        def read_files(files, read_shard):
            nonlocal pending
            for path in files:
                key = os.path.realpath(path)
                metadata, tensors = cache[key]
                source = tensors.buffer
                drain()
                start = time.perf_counter()
                _copy(source, stage[:source.numel()], pool, workers)
                stats["copy_seconds"] += time.perf_counter() - start
                views, payload, independent = _stage_views(stage, source, tensors)
                stats["shards"] += 1
                stats["copied"] += source.numel()
                stats["payload"] += payload
                stats["independent"] += independent
                pending = True
                yield path, read_shard(path, {key: (metadata, views)})
            drain()

        try:
            load(residency.engine, residency.path, dtype=residency.engine.dtype,
                 raw_cache=cache, shard_reader=read_files)
        finally:
            drain()
    print("H3_DIT_STAGING", json.dumps(stats), flush=True)
    return True
