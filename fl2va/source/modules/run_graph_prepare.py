"""Compare serial and parallel eager verification during resident VAE graph setup."""
from concurrent.futures import wait
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
import re
import shutil
import time


@contextmanager
def worker_context(replica, amp):
    import torch
    enabled, dtype, cache = amp
    with (torch.cuda.device(replica.device), torch.cuda.stream(replica.stream), torch.inference_mode(),
          torch.autocast("cuda", dtype=dtype, enabled=enabled, cache_enabled=cache)):
        yield


def capture(replica, shape, input_dtype, amp):
    import torch
    with worker_context(replica, amp):
        n, c, t, h, w = shape
        values = torch.arange(n*c*t*h*(w+1), device=replica.device, dtype=torch.int32)
        first = (((values + replica.device.index) % 179 - 89).float() / 64).to(input_dtype).view(n, c, t, h, w+1)
        static = first[..., :w].contiguous()
        replica.decoder(replica.post_quant_conv(static))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=replica.stream):
            output = replica.decoder(replica.post_quant_conv(static))
        replica.stream.synchronize()
        return first, static, output, graph


def verify(replica, amp, captured):
    import torch
    first, static, output, graph = captured
    with worker_context(replica, amp):
        previous = None
        for sample in (first, first.neg()):
            tile = sample[..., :static.shape[-1]]
            expected = replica.decoder(replica.post_quant_conv(tile if tile.shape[0] == 1 else tile.contiguous()))
            static.copy_(tile)
            graph.replay()
            actual = output.clone()
            if (not torch.equal(expected, actual) or not torch.isfinite(actual).all().item()
                    or (previous is not None and torch.equal(previous, actual))):
                raise ValueError(f"Resident VAE graph failed verification on device {replica.device.index}")
            previous = actual
        replica.stream.synchronize()
        replica._tile_graph = (graph, static, output, amp, id(replica.decoder), id(replica.post_quant_conv))
        replica._graph_tiles = 0


def prepare_all(par, batches, tile_shape, input_dtype, amp, parallel):
    workers = [(pool, r, (n, *tile_shape))
               for pool, r, n in zip(par.pools, par.replicas, batches, strict=True) if n in (1, 2)]
    pending, checks = [], []
    start = time.perf_counter()
    capture_time = 0
    try:
        for pool, replica, shape in workers:
            before = time.perf_counter()
            state = pool.submit(capture, replica, shape, input_dtype, amp).result()
            capture_time += time.perf_counter() - before
            if parallel:
                pending.append((pool, replica, state))
            else:
                pool.submit(verify, replica, amp, state).result()
            del state
        # Captures stay exclusive in both arms. Independent eager forwards and
        # replays may overlap only after the last capture has ended.
        for pool, replica, state in pending:
            checks.append(pool.submit(verify, replica, amp, state))
        for future in checks:
            future.result()
    finally:
        wait(checks)
        pending.clear()
        checks.clear()
        for _, replica, _ in workers:
            replica.stream.synchronize()
    total = time.perf_counter() - start
    print("H3_GRAPH_SETUP", json.dumps(dict(parallel=parallel, ranks=len(workers), samples=2*len(workers),
                                         total_seconds=total, capture_seconds=capture_time)), flush=True)


def install(tree, base_install, parallel):
    import run_resident_graph as graph
    graph.install(tree, base_install, replay=True, from_request=True)
    folder = tree / "attention-identity-default-v1/python/infinilm/multimodal"
    module = folder / "_h3_resident_tile_graph.py"
    helper = folder / "_h3_graph_setup.py"
    source = module.read_text()
    old = ("        for pool, replica, n in zip(par.pools, par.replicas, batches, strict=True):\n"
           "            if n in (1, 2):\n"
           "                pool.submit(prepare_worker, replica, (n, *tile_shape), input_dtype, amp, replay).result()")
    if helper.exists() or helper.is_symlink() or source.count(old) != 1:
        raise ValueError("Unexpected graph setup in the restored tree")
    new = source.replace(old, "        from ._h3_graph_setup import prepare_all\n"
                              f"        prepare_all(par, batches, tile_shape, input_dtype, amp, {parallel!r})")
    compile(new, str(module), "exec")
    shutil.copyfile(__file__, helper)
    module.write_bytes(new.encode())


def coverage(log, arm):
    from run_resident_graph import check
    graph = check(log, "B")
    timing, = [json.loads(s) for s in re.findall(r"^H3_GRAPH_SETUP (\{.*\})$", log, re.M)]
    batches, = [json.loads(s) for s in re.findall(r"^H3_VAE_GRAPH_BATCHES (\[.*\])$", log, re.M)]
    if (timing["parallel"] != (arm == "B") or timing["ranks"] != 6 or timing["samples"] != 12
            or not 0 < timing["capture_seconds"] <= timing["total_seconds"] or batches != [1]*6+[0, 0]):
        raise ValueError("Unexpected graph preparation or active ranks")
    return dict(**graph, batches=batches, preparation=timing)


if __name__ == "__main__":
    from run_tile_streams import main
    main(partial(install, parallel=True), coverage, control_install=partial(install, parallel=False))
