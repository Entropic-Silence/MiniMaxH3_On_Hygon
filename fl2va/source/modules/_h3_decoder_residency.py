"""Manage immutable VAE weights across synthetic warmup and FL2VA generation."""
from concurrent.futures import ThreadPoolExecutor

import torch

from ._h3_residency import CORESIDENT_RESERVE_BYTES, checkpoint_bytes, trim_device_caches
from ._h3_warmup import warmup_enabled, warmup_pipeline


GIB = 1 << 30
DIT_CHECKPOINT_BYTES = 66280504216
# Replicated attention weights and 1/8 of the tensor-parallel feed-forward weights.
DIT_PER_RANK_BYTES = 66280430080 - 26020915200 + 26020915200 // 8


def fits(devices, required, stage):
    available = min(torch.cuda.mem_get_info(i)[0] for i in devices)
    print("H3_VAE_MEMORY", stage, available, required, flush=True)
    return available >= required


def prefill_bytes(config, inputs):
    text = config.text_config
    vision = config.vision_config
    tokens = inputs["input_ids"].numel()
    pixels = inputs.get("pixel_values")
    patches = pixels.shape[0] if pixels is not None else 0
    text_peak = 8 * tokens**2 * text.num_attention_heads + 16 * tokens * (text.hidden_size + text.intermediate_size)
    vision_peak = 8 * patches**2 * vision.num_heads + 16 * patches * (vision.hidden_size + vision.intermediate_size)
    return 3 * GIB + max(text_peak, vision_peak)


def warmup_for_generation(pipe, components, devices, task, cleanup):
    print("H3_VAE_POLICY per-rank-admission", flush=True)
    qwen, dit = components
    q = getattr(qwen, "_residency", None)
    d = getattr(getattr(dit, "runner", None), "_residency", None)
    par = getattr(pipe.vae, "_h3_parallel_decoder", None)
    if (task != "fl2va" or not warmup_enabled() or len(devices) != 8 or par is None or not par.staged
            or q is None or d is None or not (q.coexist and d.coexist and q.release_after)
            or q.hold or q.engine is None or d.engine is not None or set(devices) != q.devices
            or q.devices != d.devices or {r.device.index for r in par.replicas} != q.devices
            or checkpoint_bytes(d.path) != DIT_CHECKPOINT_BYTES
            or not fits(devices, DIT_PER_RANK_BYTES + CORESIDENT_RESERVE_BYTES, "before_dit")):
        return warmup_pipeline(pipe, components, devices, task)

    vae = pipe.vae
    host = par.host_decoder
    tensors = {id(t): t for t in (*host.parameters(), *host.buffers())}
    weight_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    cleanup.callback(par.stage_out)

    def synthetic(decode, *args, **kwargs):
        trim_device_caches(devices)
        z = args[0] if args else kwargs["z"]
        tile_rows = vae.tile_sample_min_height // vae.spatial_compression_ratio
        tile_cols = vae.tile_sample_min_width // vae.spatial_compression_ratio
        tokens = ((vae.tokens_chunk_size + vae.token_overlap) * tile_rows * tile_cols
                  + vae.config.decoder_num_register_tokens + 1)
        scratch = 3 * GIB + z.shape[0] * 8 * vae.config.decoder_num_attention_heads * tokens**2
        if fits(devices, weight_bytes + scratch, "warm_decode"):
            try:
                try:
                    par._ensure_staged()
                except BaseException:
                    # The staging future may have failed while other uploads were in flight.
                    with par._stage_lock:
                        par._stager.shutdown(wait=True)
                        for replica in par.replicas:
                            replica.decoder = None
                        par._staging = None
                        par._stager = ThreadPoolExecutor(len(par.replicas) + 1, thread_name_prefix="h3-vae-stage")
                    raise
                result = decode(*args, **kwargs)
                if any(r.decoder is None for r in par.replicas):
                    raise RuntimeError("Incomplete synthetic VAE upload")
                par.resident_replica_ids = tuple(id(r.decoder) for r in par.replicas)
                return result
            except torch.OutOfMemoryError:
                # Only the discarded synthetic decode retries. Drain each tile worker
                # before releasing its decoder and the associated device buffers.
                fences = [pool.submit(lambda: None) for pool in par.pools]
                for fence in fences:
                    fence.result()
                for r in par.replicas:
                    r.stream.synchronize()
                par.stage_out()
                trim_device_caches(devices)
        q.release()
        try:
            return decode(*args, **kwargs)
        finally:
            par.stage_out()

    par.synthetic_decode = synthetic
    try:
        with q.held():
            ran = warmup_pipeline(pipe, components, devices, task)
    finally:
        par.synthetic_decode = None
    if par.resident_replica_ids is not None:
        def guard(module, args, kwargs):
            if par.resident_replica_ids is None:
                return
            if "input_ids" not in kwargs or not fits(devices, prefill_bytes(qwen.config, kwargs), "formal_prefill"):
                par.stage_out()
                trim_device_caches(devices)

        handle = qwen.model.register_forward_pre_hook(guard, with_kwargs=True)
        cleanup.callback(handle.remove)
    return ran
