"""Cross-compile the explicit NineToothed row reduction for the contest's gfx936 target."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import shutil
from unittest.mock import patch


HERE=Path(__file__).resolve().parent


def compile_all(dest):
    import triton
    from triton.backends.compiler import GPUTarget
    from ifab_triton_compat import install
    install()
    # The cross compiler receives explicit hardware geometry, and never executes a device kernel here.
    target=GPUTarget("hip","gfx936",64)
    triton.runtime.driver.set_active(SimpleNamespace(get_current_target=lambda:target,get_current_device=lambda:0,
        utils=SimpleNamespace(get_device_properties=lambda device: {"max_num_regs":65536})))
    template=(HERE/"welford_vision.py").read_text()
    dest.mkdir(parents=True,exist_ok=True)
    info={}
    for width in (1152,4608):
        with TemporaryDirectory() as temp:
            tmp=Path(temp)
            file=tmp/f"vision_welford_{width}.py"
            file.write_text(template.replace("WIDTH",str(width)).replace("CHUNKS",str((width+1023)//1024)))
            spec=importlib.util.spec_from_file_location(file.stem,file)
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            # AOT writes the HSACO and host wrapper before retrieving a live Torch stream for its Python callable.
            # Building on a CPU-only host requires the artifacts only.
            with patch("ninetoothed.aot._load_launch_func",return_value=None):
                module.make(width,tmp)
            name=f"h3_vision_welford_{width}"
            output=dest/(name+".so")
            shutil.copyfile(tmp/output.name,output)
            info[str(width)]={"library":output.name,"sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
                  "generated":[json.loads((tmp/f"{name}_{variant}.manifest.json").read_bytes())
                               for variant in ("aligned","inner1","generic")]}
    (dest/"welford-build.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    compile_all(p.parse_args().output)
