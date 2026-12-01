"""Use the measured BLAS backend for physically packed POD QKV weights on eight GPUs."""
from functools import partial
import json
import os
from pathlib import Path
import re


ADAPTER = "980383927e8457e8fd22f9117fb32ec71af4e4d74f27dbef89565a298d282971"
HISTORICAL_ADAPTER = "2756f39e8d8b3586152dc5bfc4328b0d137e1790ef1a5df5e89f0f3f08a750ee"
CORE = "e989c17f649643da1b0568f7c406c9ea8c46e06c9815d711b3f08e82b300575b"
INFOP = "71dab702c4d1b2dd0c9611500c668bf1e38dd5445531e9fdb4c74945263af0d3"


def install_dispatch(tree, arm, *, binary=None, expected_adapter=ADAPTER):
    import atexit
    import ctypes
    import hashlib
    from unittest.mock import patch
    import infinicore
    import torch

    if binary is None:
        binary = Path(__file__).resolve().with_name("libh3_column_blas.so")
    for name, expected in (("attention-identity-default-v1/lib/libinfinicore_cpp_api.so", CORE),
                           ("gemm-lengths-v1/lib/libinfiniop.so", INFOP)):
        lib = tree / name
        if hashlib.sha256(lib.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected QKV runtime: {lib}")
        ctypes.CDLL(str(lib), mode=os.RTLD_NOW | os.RTLD_NOLOAD | os.RTLD_GLOBAL)
    if hashlib.sha256(binary.read_bytes()).hexdigest() != expected_adapter:
        raise ValueError("Unexpected prepacked QKV adapter")
    api = ctypes.CDLL(str(binary), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    for name, argc in dict(prepare_qkv=1, start_qkv=1, qkv_count=2, finish_qkv=0, release_qkv_rank=1).items():
        function = getattr(api, name)
        function.argtypes, function.restype = [ctypes.c_int] * argc, ctypes.c_int

    def checked(fn, *args):
        status = fn(*args)
        if status != 0:
            raise RuntimeError(f"{fn.__name__}{args} returned {status}")

    def select(rank):
        infinicore.set_device(infinicore.device("cuda", rank))

    prepared = []
    active = False
    previous = infinicore.device._from_infinicore_device(infinicore.get_device())

    def close():
        nonlocal active
        hits, copies = [0] * 8, [0] * 8
        if active:
            for rank in prepared:
                torch.cuda.synchronize(rank)
            hits = [api.qkv_count(i, 0) for i in prepared]
            copies = [api.qkv_count(i, 1) for i in prepared]
            checked(api.finish_qkv)
            active = False
        try:
            for rank in prepared:
                select(rank)
                checked(api.release_qkv_rank, rank)
        finally:
            infinicore.set_device(previous)
        return dict(arm=arm, hits=hits, extra_weight_copies=copies, prepared=prepared)

    try:
        # Only descriptor construction consumes this selector. Later unrelated GEMMs
        # use the released policy. Both arms perform the same descriptor preparation.
        with patch.dict(os.environ, INFINICORE_HYGON_GEMM="blas", H3_BW_GEMM_SELECTIVE="0"):
            for rank in range(8):
                select(rank)
                prepared.append(rank)
                checked(api.prepare_qkv, rank)
        if arm == "B":
            checked(api.start_qkv, 1)
            active = True
    except BaseException:
        close()
        raise
    finally:
        infinicore.set_device(previous)
    atexit.register(lambda: print("H3_COLUMN_BLAS", json.dumps(close()), flush=True))


def coverage(log, arm):
    from run_column_qkv import coverage as column_coverage
    result = column_coverage(log, arm)
    entry, = re.findall(r"^H3_COLUMN_BLAS (\{.*\})$", log, re.M)
    blas = json.loads(entry)
    if (blas["arm"] != arm or blas["prepared"] != list(range(8))
            or blas["hits"] != result["pod_calls"] or blas["extra_weight_copies"] != [0] * 8):
        raise ValueError(f"Incomplete direct BLAS comparison: {blas}")
    result["blas"] = blas
    return result


if __name__ == "__main__":
    from run_column_qkv import install
    from run_tile_streams import main
    install_arm = partial(install, blas_script=Path(__file__).resolve())
    main(partial(install_arm, arm="B"), coverage, control_install=partial(install_arm, arm="A"))
