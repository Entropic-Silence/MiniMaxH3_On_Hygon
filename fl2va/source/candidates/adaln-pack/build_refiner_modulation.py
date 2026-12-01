"""Combine request-scoped text reuse and direct AdaLN packing with the validated QKV layout."""
from pathlib import Path
import sys
from unittest.mock import patch

from build_modulation import modify as install_modulation, qkv
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"refiner-cache"))
from build_refiner import modify as install_refiner


if __name__=="__main__":
    original=qkv.build_extension
    def build(tree,work,*args):
        install_refiner(work)
        install_modulation(work)
        binary,info=original(tree,work,*args)
        if not {"h3_modulation_packs","h3_refiner_count"} <= qkv.symbols(binary,"--defined-only"):
            raise ValueError("Missing native coverage counters")
        return binary,info
    sys.argv.append("--sequence-only")
    with patch.object(qkv,"build_extension",build):
        qkv.main()
