"""Measure graph replay on immutable resident VAE replicas using fresh video tiles."""
from functools import partial
import json
import os
import re
import shutil
import sys


def prepare_worker(replica, shape, input_dtype, amp, replay):
    import torch
    device = replica.device
    enabled, dtype, cache = amp
    with (torch.cuda.device(device), torch.cuda.stream(replica.stream), torch.inference_mode(),
          torch.autocast("cuda", dtype=dtype, enabled=enabled, cache_enabled=cache)):
        def eager(tile):
            return replica.decoder(replica.post_quant_conv(tile))

        # A sliced tile has the same spatial stride pattern as a window from a wider clip.
        n, c, t, h, w = shape
        values = torch.arange(n * c * t * h * (w + 1), device=device, dtype=torch.int32)
        first = (((values + device.index) % 179 - 89).float() / 64).to(input_dtype).view(n, c, t, h, w + 1)
        second = first.neg()
        static = first[..., :w].contiguous()
        eager(static)
        graph = None
        if replay:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=replica.stream):
                output = eager(static)
        else:
            eager(static)
        previous = None
        for sample in (first, second):
            tile = sample[..., :w]
            # The released dispatcher concatenates a group of two or more windows.
            expected = eager(tile if n == 1 else tile.contiguous())
            static.copy_(tile)
            if replay:
                graph.replay()
                trial = output.clone()
            else:
                trial = eager(static)
            if not torch.equal(expected, trial) or not torch.isfinite(trial).all().item():
                raise ValueError(f"Device {device.index} changed the synthetic tile")
            if previous is not None and torch.equal(previous, trial):
                raise ValueError(f"Device {device.index} reused a previous tile result")
            previous = trial
        replica.stream.synchronize()
        if replay:
            replica._tile_graph = (graph, static, output, amp, id(replica.decoder), id(replica.post_quant_conv))
        replica._graph_tiles = 0


def request_batches(vae, count, argv):
    import argparse
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    args, _ = parser.parse_known_args(argv)
    if not args.width or not args.height:
        return [1] * count
    rows = vae._split_tiles(args.height, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height)[0]
    cols = vae._split_tiles(args.width, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width)[0]
    tiles = len(rows) * len(cols)
    limit = max(1, int(os.environ.get("H3_VAE_TILE_BATCH", "1")))
    return [min(limit, len(range(rank, tiles, count))) for rank in range(count)]


def prepare(par, z, replay, from_request=False):
    import torch
    from infinilm.multimodal.minimax_h3_vae_parallel import _autocast_state
    from infinilm.multimodal._h3_residency import trim_device_caches
    vae = par.vae
    if z.shape[0] != 1 or not vae.use_tiling:
        return
    tile_shape = (z.shape[1], vae.tokens_chunk_size + vae.token_overlap,
                  vae.tile_sample_min_height // vae.spatial_compression_ratio,
                  vae.tile_sample_min_width // vae.spatial_compression_ratio)
    batches = request_batches(vae, len(par.replicas), sys.argv[1:]) if from_request else [1] * len(par.replicas)
    amp = _autocast_state("cuda")
    input_dtype = par._graph_warm_dtype
    for replica in par.replicas:
        replica.stream.synchronize()
    # Capture on each replica's original worker, with other workers idle.
    try:
        for pool, replica, n in zip(par.pools, par.replicas, batches, strict=True):
            if n in (1, 2):
                pool.submit(prepare_worker, replica, (n, *tile_shape), input_dtype, amp, replay).result()
    except torch.OutOfMemoryError:
        if not from_request:
            raise
        for pool, replica in zip(par.pools, par.replicas, strict=True):
            pool.submit(release, replica).result()
        trim_device_caches([r.device.index for r in par.replicas])
        print("H3_VAE_GRAPH_MEMORY_FALLBACK", flush=True)
        return
    trim_device_caches([r.device.index for r in par.replicas])
    print("H3_VAE_GRAPH_PREPARED", len(par.replicas), str(input_dtype), flush=True)
    if from_request:
        print("H3_VAE_GRAPH_BATCHES", json.dumps([n if n in (1, 2) else 0 for n in batches]), flush=True)


def replay_window(replica, local, windows):
    import torch
    from infinilm.multimodal.minimax_h3_vae_parallel import _autocast_state
    state = getattr(replica, "_tile_graph", None)
    if state is None or not windows or local.shape[0] != 1 or not torch.is_inference_mode_enabled():
        return None
    graph, static, output, amp, decoder_id, post_id = state
    if (len(windows) != static.shape[0] or local.shape[1:3] != static.shape[1:3]
            or local.dtype != static.dtype or local.device != static.device
            or _autocast_state("cuda") != amp or id(replica.decoder) != decoder_id
            or id(replica.post_quant_conv) != post_id or torch.cuda.current_stream() != replica.stream):
        return None
    tiles = [local[..., top:bottom, left:right] for top, bottom, left, right in windows]
    if any(tile.shape[-2:] != static.shape[-2:] for tile in tiles):
        return None
    if len(tiles) == 1:
        static.copy_(tiles[0])
    else:
        if int(os.environ.get("H3_VAE_TILE_BATCH", "1")) < len(tiles):
            return None
        for index, tile in enumerate(tiles):
            static[index:index + 1].copy_(tile)
    graph.replay()
    # Later replays overwrite the graph's output. The released dispatcher owns this copy.
    decoded = output.clone()
    replica._graph_tiles += len(tiles)
    return [decoded] if len(tiles) == 1 else list(decoded.split(1, dim=0))


def release(replica):
    if hasattr(replica, "_tile_graph"):
        replica.stream.synchronize()
        del replica._tile_graph
    if hasattr(replica, "_graph_tiles"):
        del replica._graph_tiles


def install(tree, original_install, replay, from_request=False):
    import resident_release
    from run_native import digest
    original_install(tree)
    folder = tree / "attention-identity-default-v1/python/infinilm/multimodal"
    helper = folder / "_h3_resident_tile_graph.py"
    if helper.exists() or helper.is_symlink():
        raise ValueError("Unexpected resident graph helper")
    policy = folder / "_h3_decoder_residency.py"
    dispatch = folder / "minimax_h3_vae_parallel.py"
    identity = "                par.resident_replica_ids = tuple(id(r.decoder) for r in par.replicas)"
    workers = "                    decoded = self._decode_windows(replica, local, windows)"
    teardown = "            for replica in self.replicas:\n                replica.decoder = None"
    formal = "            return decode(*args, **kwargs)\n        finally:\n"
    replacements = {
        policy: [(identity, "                from ._h3_resident_tile_graph import prepare\n"
                           f"                prepare(par, z, {replay!r}, from_request={from_request!r})\n" + identity)],
        dispatch: [
            ("        height = z.shape[-2] * vae.spatial_compression_ratio",
             "        if self.synthetic_decode is not None:\n            self._graph_warm_dtype = z.dtype\n"
             "        height = z.shape[-2] * vae.spatial_compression_ratio"),
            (workers, "                    from ._h3_resident_tile_graph import replay_window\n"
                      "                    decoded = replay_window(replica, local, windows)\n"
                      "                    if decoded is None:\n    " + workers),
            (teardown, "            from ._h3_resident_tile_graph import release\n"
                       "            for replica in self.replicas:\n                release(replica)\n"
                       "                replica.decoder = None"),
            (formal, "            result = decode(*args, **kwargs)\n"
                     "            if decoder.resident_replica_ids is not None:\n"
                     "                import json\n"
                     "                print('H3_VAE_GRAPH_TILES', json.dumps([getattr(r, '_graph_tiles', 0)\n"
                     "                      for r in decoder.replicas]), flush=True)\n"
                     "            return result\n        finally:\n"),
        ],
    }
    for path, edits in replacements.items():
        if digest(path) != resident_release.SOURCES[path.name]:
            raise ValueError(f"Unexpected source digest: {path}")
        source = path.read_text(encoding="utf-8")
        for old, new in edits:
            if source.count(old) != 1:
                raise ValueError(f"Unexpected resident source around {old}")
            source = source.replace(old, new)
        compile(source, str(path), "exec")
        path.write_bytes(source.encode())
    shutil.copyfile(__file__, helper)


def check(log, arm):
    prepared = re.findall(r"^H3_VAE_GRAPH_PREPARED 8 (torch\.\w+)$", log, re.M)
    tiles = [json.loads(s) for s in re.findall(r"^H3_VAE_GRAPH_TILES (\[.*\])$", log, re.M)]
    expected = [7, 7, 7, 7, 7, 7, 0, 0] if arm == "B" else [0] * 8
    if len(prepared) != 1 or tiles != [expected]:
        raise ValueError(f"Unexpected POD graph coverage: {prepared}, {tiles}")
    return dict(input_dtype=prepared[0], captured=(arm == "B"), replayed_tiles=tiles[0])


if __name__ == "__main__":
    from run_tile_streams import main
    main(partial(install, replay=True), check, control_install=partial(install, replay=False))
