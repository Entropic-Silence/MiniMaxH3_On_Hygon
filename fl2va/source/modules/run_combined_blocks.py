"""Use the same native projection functions for request-scoped text reuse and packed AdaLN."""
import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import sys
from unittest.mock import patch


BINARY="ba8355f3c94abd3c364e08abc284a9700b747b2a9e5f85ff31a90cee267f3ab6"


def install(tree, base, case, packed):
    import run_refiner_cache as refiner
    import run_resident_graph as graph
    import run_graph_prepare
    afs=Path(os.environ["IFAB_AFS_HOME"])
    archive=Path(__file__).resolve().with_name("refiner-modulation-qkv.zip")
    if not archive.is_file():
        archive=afs/"h3-qkv-column-load/refiner-modulation-qkv.zip"
    with patch.object(refiner,"artifacts",return_value=(archive,BINARY)):
        refiner.install(tree,base,enabled=True,case=case)
    if case=="pod":
        # The cache installer already staged the request-shaped graph. Apply only the
        # original parallel verification edit; its source anchors validate the installed graph.
        with patch.object(graph,"install",return_value=None):
            run_graph_prepare.install(tree,base,parallel=True)
    aux=afs/"h3-dit-shard-prefetch/run_modulation.py"
    if hashlib.sha256(aux.read_bytes()).hexdigest()!="77fb2b95e81e2be5eb57e8f8601f3affcabfd8ad03ca2274a7842d23395adbaa":
        raise ValueError("Unexpected AdaLN coverage helper")
    policy=tree/"attention-identity-default-v1/python/infinilm/multimodal/_h3_decoder_residency.py"
    anchor='    print("H3_VAE_POLICY per-rank-admission", flush=True)'
    text=policy.read_text()
    if text.count(anchor)!=1:
        raise ValueError("Unexpected warmup for combined blocks")
    setup=("    import os, runpy\n    from __main__ import TimingReport\n"
           f"    os.environ['H3_ADALN_PACKED_SEND'] = '{int(packed)}'\n"
           f"    runpy.run_path({str(aux)!r})['audit'](TimingReport)\n")
    text=text.replace(anchor,setup+anchor)
    compile(text,str(policy),"exec")
    policy.write_bytes(text.encode())


def read_dispatch(log,case,packed):
    import run_refiner_cache as refiner
    from run_graph_prepare import coverage as check_setup
    with patch.object(refiner,"REFINER_BINARY",BINARY):
        info=refiner.coverage(log,"B",case)
    counts,=map(json.loads,re.findall(r"^H3_MODULATION_PACKS (.+)$",log,re.M))
    calls=9 if case=="pod" else 49
    if counts!=[calls if packed else 0]*8:
        raise ValueError(f"Incomplete combined-block dispatch: {counts}")
    graph=info.pop("vae")
    if case=="pod":
        info["graph_preparation"]=check_setup(log,"B")["preparation"]
    return dict(**graph,**info,packed_adaLN_steps=counts)


def full_coverage(log,tiles):
    if tiles==[7]*6+[0,0]:
        return read_dispatch(log,"pod",True)
    if tiles==[14]*8:
        return read_dispatch(log,"historical",True)
    raise ValueError(f"Unexpected video tile layout: {tiles}")


if __name__=="__main__":
    pre=argparse.ArgumentParser(add_help=False)
    pre.add_argument("--compare-order",choices=("AB","BA"))
    args,rest=pre.parse_known_args()
    afs=Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    sys.path[1:1]=[str(afs/n) for n in ("h3-fl2va-sequence-release","h3-historical-qkv-blas",
                      "h3-sequence-graph","h3-resident-graph-native","h3-graph-setup-schedule")]
    if args.compare_order:
        if rest:
            raise ValueError("Paired mode takes only --compare-order")
        runner=afs/"h3-historical-qkv-blas/run_tile_streams.py"
        if hashlib.sha256(runner.read_bytes()).hexdigest()!="5490dbf1c6986d34a48f3fe12a394dd2bd712e0f0353d9da9a4125371efb6f14":
            raise ValueError("Unexpected historical paired harness")
        sys.argv[1:]=["--order",args.compare_order]
        runpy.run_path(str(runner))["main"](partial(install,case="historical",packed=True),
                            lambda log,arm:read_dispatch(log,"historical",arm=="B"),
                            control_install=partial(install,case="historical",packed=False),case="historical")
    else:
        sys.argv[1:]=rest
        from run_linear_reference import run_reference
        import run_resident_graph as graph
        run_reference(__file__,graph,"_h3_resident_tile_graph.py",partial(install,case="historical",packed=True),
                      full_coverage,case_installers={"pod":partial(install,case="pod",packed=True)})
