"""Compare request-shaped graph replay and fresh PyTorch generation on both official video sizes."""
from functools import partial
import json
import re

import run_resident_graph as graph
from run_linear_reference import run_reference


def graph_coverage(log, expected):
    dtype, = re.findall(r"^H3_VAE_GRAPH_PREPARED 8 (torch\.\w+)$", log, re.M)
    batches, = re.findall(r"^H3_VAE_GRAPH_BATCHES (\[.*\])$", log, re.M)
    tiles, = re.findall(r"^H3_VAE_GRAPH_TILES (\[.*\])$", log, re.M)
    if (dtype != "torch.bfloat16" or json.loads(tiles) != expected
            or json.loads(batches) != [n // 7 for n in expected]):
        raise ValueError("Unexpected graph batch size or incomplete formal tile coverage")
    return dict(input_dtype=dtype, tiles=expected, batches=json.loads(batches))


if __name__ == "__main__":
    run_reference(__file__, graph, "_h3_resident_tile_graph.py",
                  partial(graph.install, replay=True, from_request=True), graph_coverage)
