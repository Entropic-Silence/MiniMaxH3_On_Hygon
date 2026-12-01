"""Compare the original and packed main-block QKV projections on full 768x768 requests."""
from functools import partial
import json
import os
from pathlib import Path
import re
import sys


def install_dispatch(tree, arm):
    # The generator runs in a separate interpreter with only the sealed package paths.
    import runpy
    here = Path(__file__).resolve().parent
    api = runpy.run_path(str(here / "run_column_blas.py"))
    api["install_dispatch"](tree, arm, binary=here / "libh3_historical_blas.so",
                            expected_adapter=api["HISTORICAL_ADAPTER"])


def coverage(log, arm):
    from run_graph_reference import graph_coverage
    from run_sequence_blas import SEQUENCE_BINARY
    def marker(name):
        line, = re.findall(r"^" + name + r" (.+)$", log, re.M)
        return json.loads(line)

    qkv, blas, steps = (marker(k) for k in ("H3_COLUMN_QKV", "H3_COLUMN_BLAS", "H3_COLUMN_STEPS"))
    active = arm == "B"
    if (qkv["arm"] != arm or qkv["binary_sha256"] != SEQUENCE_BINARY or qkv["uploads_checked"] != 8
            or qkv["constructed"] != [50 * active] * 8 or qkv["pod_calls"] != [0] * 8
            or qkv["all_calls"] != [50 * 50 * active] * 8 or len(steps) != 49 or min(steps) <= 0
            or blas["arm"] != arm or blas["prepared"] != list(range(8))
            or blas["hits"] != [49 * 50 * active] * 8 or blas["extra_weight_copies"] != [0] * 8):
        raise ValueError(f"Unexpected historical QKV coverage: {qkv}, {blas}")
    return dict(qkv=qkv, blas=blas, dit_seconds=steps, vae=graph_coverage(log, [14] * 8))


if __name__ == "__main__":
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    sys.path[1:1] = [str(afs / name) for name in (
        "h3-fl2va-sequence-release", "h3-sequence-graph", "h3-resident-graph-native")]
    from run_column_qkv import install
    from run_resident_graph import install as install_graph
    from run_sequence_blas import SEQUENCE_BINARY
    from run_tile_streams import main

    setup = partial(install, archive_name="sequence-qkv.zip", expected_binary=SEQUENCE_BINARY,
                    blas_script=Path(__file__).resolve(), native_entry_only=True,
                    decoder_install=partial(install_graph, replay=True, from_request=True))
    main(partial(setup, arm="B"), coverage, control_install=partial(setup, arm="A"), case="historical")
