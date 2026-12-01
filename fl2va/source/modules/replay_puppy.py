"""Standalone scheduler upload for the preliminary eight-card replay.

Replay the preliminary dog case with the sealed original runtime or a built release.

python reproduce_preliminary.py [pod|historical] [native|reference|compare]
Pass --release DIR for the clean built 5db2953 checkout, or --restored DIR for the
verified portable archive restoration. Without either flag, prefer the account's
original sealed AFS tree. The default is the historical performance
regression. Select pod for the preliminary guide's 576x384 output.
Comparison accepts --native-dir and --reference-dir from runs of this selector.
"""
import argparse
from functools import lru_cache
import hashlib
import io
import json
import os
import shlex
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile


PIN = "5db295354b2dc93ae99a57fab435532b2f026a26"
IMAGE = "c053d4ac8eeb7cf2e96c775b6d073a4f51e5bc64af6a8946be664c876c277427"
SOURCE = "cfc760d64eeef6d3b47c16b1be36856a3ecd7e6448183dd7b3e8aa85d1457512"
DEFAULTS = "43b774d4c39b9aac6a1aabe914a5fb7949ff2e43a77f36d2ec1945ecaca64eea"
INDEX_CLI = "496f43e4e91479728dc211a27049801bacd3e5c4fbe2118c5aa58547f197c447"
INDEX_COMPARE = "24f3439e11e98d979ec8cee5f76284079dad87cb4668cf0f109b7904e8641bc3"
INDEX_VERIFY = "7f23fc5694386fe79546c923e7965816d581b525df6baea37d69e02e226a62d3"
ENV_HASHES = {"0f85e31940520dfffb2b0089386503f814e5794b963abe2d7cd624fa6355c54f",
              "ebdae66efb652b5bf8d37a7bc2183a74af1eb018d79b8cd40411790fdae10e11"}
LIBRARIES = {
    "attention-identity-default-v1/lib/libinfinicore_cpp_api.so": "e989c17f649643da1b0568f7c406c9ea8c46e06c9815d711b3f08e82b300575b",
    "attention-identity-default-v1/python/infinilm/lib/_infinilm.cpython-311-x86_64-linux-gnu.so": "3fec839d51d2e2e3544d999ea0a9e33f785b907eadbfb76ff3322d182de48c20",
    "gemm-lengths-v1/lib/libinfiniop.so": "71dab702c4d1b2dd0c9611500c668bf1e38dd5445531e9fdb4c74945263af0d3",
    "pylib/flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so": "a56d9b54127d86777b55b41e06b55d246897f7ea202048af8413d9d65f1f4395",
    "attention-identity-default-v1/lib/libh3_dense_attention.so": "f338324d85f9f9dc50f2982bcc7b9e24c0711ddd1b06dd00f60d208319ba6b3f"}
PINNED_DECODER = 'eJydVktv4zYQvvtXTH2R1MiKvccAKlC02+M2QItevAZBmyObjSyqJOXYG+S/d/jQw06yQGvAkDicxzczHzmaz+e/HHD3BAJ3SqCAIwrJge+5bIwFe0Co5Jnkj7//CideS8GtVA20WlWyxmI+n8/ksVXaAtf7lmuD/fpvo5pZpdURWm4PtdxC3Hik5WywOs1mAiugcC3ubOp089599jAD+qHWShsoYb3x62dpD2RYqBab1FjtjbIMuIGdaixBRx0s3Y8bgxSoJt1htyAr5EdTnKRAlUFZwiqH5PPZYaBs8cx3tr6AahC8CgSDZPAa1oTpA5/r5WbQrVoHvqoVt2lQKvgJNd8j09xiBrKCd+SAtUFYDm6epXC1OaDcHyw5jCZRHFdhdwyt+RFd9NGNlUGyngBUOmhSGyYJBU5EyNlY0YnjOyrclZxSSf1ejyssAqwMfighjc1dJ14j2QztXidBLdncBBtJUPCWmi7SKvnN430JOF7ByG/9KkR+Pb9MQ78m2S3OsN1aA9JAoyx8oXa/DezrNcT1TRwtf4xenBLbcoPZGEZ0OhyWMvhYL1YbWMT35QbuYAX3nhwEJnSFN8ILfOcdnP/D905IRTFraew7jPfb2bU2M/zY1p4VpjvG9HrZ98nh7SmbzLM4xJ7w1tHhirf/gQI3LU/+8gdRUKEaQ2U19FpVqGNj+4YaF2DwFkTJ5tZZz5+d6ho7sGh0xbcmdY1YTFy15CeDn2BZLJerjxz6g/tCuhNnAxGIZ66pQBV1AQb5JEovY4bq24gY0hHlGsjY71scsUy975f+bQJoJBtvLqmDkm4XPFus7t/P9pMnAc+3jgLfZJt6B3lg8uqBmv8RnFgVr2mJUH3TwA8GN16wv3N3XGCzwxHlgCVwVOM/ndQoko1H7g7sFXnf8OWLClONb2uMzIyqMYZG2+mGENHccZHK4WzlnpdlYG5gZBkeeaBKGR45lamkf/7m1rjtY9kL8ivQ5dUqb92wEqXLLSSTh0cZHuuHFZ00mp0VMNYQAMbc6EoYO9KhZCwJbfBjWNNh7kdy8bPed3Rs7KPfSQWanZatg1MyJtSOsWxiWXAhGI8maeLnWZKDvbRYuuH9Hd3FQnW27exbddJx90u08g9nZ9LoLTSbNNx3Q0HXrCBWOvOUMbdDEAuNRtUnTDNnT/HuE6ptJffmvlViMX6eFM5H4vS5YBbPNs36jpuudrOz/9xwCMLAzvtvjpjcxUHo4YiOqJsG61w2RFRbfsrukq9NEtHLxn27eKPxEnHOQz0m1/MojFkUxychHfHcwpR/6g5zPNPtzdSTX2XvGj9raTFkdxVYc0nX7x8XY/H4+SxtunRYAvZ1EhhGZ8hf0qts9i85/UiG'
HERE = Path(__file__).resolve().parent


def digest(path, normalized=False):
    if normalized:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def profile(case):
    width, height, steps = (576,384,10) if case == "pod" else (768,768,50)
    return dict(case=case, width=width, height=height, steps=steps, frames=124,
                fps=24, duration_seconds=124/24, audio_required=True, seed=42,
                prompt="A dog falls asleep", image_sha256=IMAGE)


def platform_runtime():
    runtime = {"passed": False, "python": sys.version.split()[0], "bf16_ordinals": []}
    try:
        import torch
        runtime["torch_version"] = str(torch.__version__)
        runtime["hip_version"] = torch.version.hip
        runtime["device_count"] = torch.cuda.device_count()
        runtime["architectures"] = []
        for i in range(runtime["device_count"]):
            props = torch.cuda.get_device_properties(i)
            runtime["architectures"].append(props.gcnArchName.split(":")[0])
            if (torch.ones(1, device=f"cuda:{i}", dtype=torch.bfloat16) + 1).item() != 2:
                raise RuntimeError(f"BF16 addition failed on cuda:{i}")
            runtime["bf16_ordinals"].append(i)
        runtime["passed"] = (sys.version_info[:2] == (3, 11) and runtime["architectures"] == ["gfx936"] * 8
                             and runtime["torch_version"] == "2.9.0"
                             and runtime["hip_version"] == "6.3.26093")
    except Exception as exc:
        runtime["error"] = f"{type(exc).__name__}: {exc}"
    return runtime


def bootstrap(receipt):
    require(receipt.is_file(), "No validated runtime.json for the current account")
    record = json.loads(receipt.read_text())
    details = json.loads(next(line for line in reversed(record["details"].splitlines()) if line.startswith("{")))
    require(record.get("validated")=="HIP gfx936, eight distinct ordinals and BF16 device operations" and
            details.get("n")==8 and len(details.get("arches",[]))==8 and
            all(a.split(":")[0]=="gfx936" for a in details["arches"]) and details.get("torch")=="2.9.0" and
            details.get("hip")=="6.3.26093" and details.get("python")==record["python"], "Bootstrap runtime/architecture differs")
    require(Path(record["python"]).is_absolute() and Path(record["python"]).is_file(), "Bootstrap interpreter is unavailable")
    require(set(record["environment"]) <= {"PYTHONPATH","LD_LIBRARY_PATH"}, "Unexpected bootstrap environment")
    return record, details


def apply_bootstrap_paths(env, record, details):
    for key,val in record["environment"].items():
        # The sealed model packages precede generic paths. Only the verified torch
        # package and torch's own libraries take precedence over the sealed paths.
        paths = [p for p in val.split(os.pathsep) if p]
        module = Path(details["module"]).resolve()
        first = [p for p in paths if Path(p).resolve() in (module.parents[1],module.parent/"lib")]
        env[key] = os.pathsep.join(dict.fromkeys(first+[p for p in env.get(key,"").split(os.pathsep) if p]+paths))


def restored_tree(root):
    root = root.resolve()
    r = json.loads((root/"restore-receipt.json").read_text())
    seal = root/"diagnostics/attention-identity-default-seal-v1.json"
    expected_seal = "3aefe32cc014ab9aaaebf3b1f0ad767d217d850d9deb932cd8eb7080d52aa8f9"
    require(r.get("schema_version")==1 and r["seal_sha256"]==expected_seal==digest(seal),
            "Historical restoration seal differs")
    # The archive hashes were verified during extraction. Pin all twelve records
    # (including the original tree, native base, Python deps and vendor wheel).
    archives = json.dumps(r["archives"],sort_keys=True,separators=(",",":")).encode("ascii")
    require(hashlib.sha256(archives).hexdigest()=="41d4fb799c5019656b93a21ed64fa845b8754ef427b7acc915f466011d628567",
            "Restoration source archive receipts differ")
    files = {row["path"]:row for row in r["artifacts"]}
    expected = dict(LIBRARIES)
    expected["env-owned.sh"] = "0f85e31940520dfffb2b0089386503f814e5794b963abe2d7cd624fa6355c54f"
    expected["attention-identity-default-v1/python/infinilm/multimodal/_h3_defaults.py"] = DEFAULTS
    expected["h3-extreme/InfiniLM/examples/minimax_h3.py"] = "c3c81d471ffbb1fb35fa4ae6077c1bf380a31e26650a9fc7274532d2e18207f7"
    require(len(files)==len(r["artifacts"]) and set(files)==set(expected),"Restored artifact list differs")
    for name,want in expected.items():
        f = root/name
        require(f.resolve().is_relative_to(root) and f.stat().st_size==files[name]["bytes"] and
                files[name]["sha256"]==want==digest(f),f"Restored artifact differs: {name}")
    activation = root/"activate-portable.sh"
    require(digest(activation)==r["activation_sha256"]=="f1116ba5e2d8391301f318156069dba2baebdafe25eb641f8016a1ca06380ff8",
            "Portable activation differs")
    require(r["image_sha256"]==IMAGE==digest(root/"assets/first_frame.png"),"Restored input differs")
    return root/"h3-extreme","portable-historical-seal",str(activation)


def checkpoint(path):
    modular = path/"diffusers" if (path/"diffusers").is_dir() else path
    indexes = {"model_index.json":"5a587fe13b2371427415ac892463142683aefcd8d322e274a3a095eac37ac7d2",
               "modular_model_index.json":"a2b6a210e482ffb78e613b553f570c44e101afce6741bd4ed91429d0559af031"}
    for name,expected in indexes.items():
        if digest(modular/name,True)!=expected:
            return None
    # Historical revision 42ed227e. Stat shards on the shared mount, without reading 144 GB
    # into the timed job. This verifies the layout and byte counts, not shard content hashes.
    components = {"text_encoder": (14,66714912872), "transformer": (14,66280504216),
                  "vae": (3,10415558888), "audio_vae": (1,605429340)}
    for name,expected in components.items():
        sizes = [f.stat().st_size for f in (modular/name).glob("*.safetensors")]
        if (len(sizes),sum(sizes))!=expected:
            return None
    return dict(indexes=indexes,component_counts_and_bytes=components)


def source_tree(afs, release, team=None):
    main_account = "8e87883da5d54762aaefa82f6dc8eb74"
    second_account = "155ef2984e4f445b83331919ce6fc052"
    mapping = {"8e87883da5d54762aaefa82f6dc8eb74":main_account,
               "c8dfb113e02845af95909d9463052a1f":main_account,second_account:second_account}
    expected_account = mapping.get(afs.name,afs.name)
    if team=="Entropic":
        require(mapping.get(afs.name,main_account)==main_account,"Team selection conflicts with the mounted account.")
    if team=="ljy060802":
        require(mapping.get(afs.name,second_account)==second_account,"Team selection conflicts with the mounted account.")
        expected_account = second_account
    roots = [afs/"h3"]
    if expected_account in (main_account,second_account):
        roots.append(Path("/public/home/aclsylqidf/infinifabric-users/users")/expected_account/"h3")
    for old in dict.fromkeys(roots):
        sealed = old/"diagnostics/attention-identity-default-seal-v1.json"
        envfile = old/"env-owned.sh"
        try:
            available = sealed.is_file() and envfile.is_file()
        except PermissionError:
            available = False
        if not available:
            continue
        seal = json.loads(sealed.read_text())
        require(seal.get("adopted") and seal.get("actual_default_gpu_validation") == "passed" and
                seal.get("account") == expected_account and
                seal.get("source_sha256") == SOURCE and seal.get("code_defaults_sha256") == DEFAULTS and
                digest(envfile) == seal.get("default_env_sha256") in ENV_HASHES, "Historical AFS seal differs")
        for name, expected in LIBRARIES.items():
            require(digest(old/name) == expected, f"Historical native library differs: {name}")
        require(digest(old/"attention-identity-default-v1/python/infinilm/multimodal/_h3_defaults.py", True) == DEFAULTS,
                "Historical Python defaults differ")
        return old/"h3-extreme", "historical-seal", str(envfile)
    require(release is not None, "Supply the clean built release at --release, or restore the sealed AFS runtime.")
    def git(*arguments):
        return subprocess.check_output(["git","-C",str(release),*arguments], text=True).strip()
    require(git("rev-parse","HEAD") == PIN and not git("status","--porcelain","--untracked-files=no"),
            f"Release must be an unmodified checkout of {PIN}.")
    src = release/"implementation"
    require((src/".infini/lib/libinfiniop.so").is_file() and
            any((src/"InfiniLM/python/infinilm/lib").glob("_infinilm*.so")),
            "The release checkout requires its existing InfiniCore and InfiniLM build.")
    dense = "libh3_dense_attention.so"
    require(any((folder/dense).is_file() for folder in (src/".infini/lib",src/"InfiniLM/python/infinilm/lib")),
            "The existing installation is missing the preliminary dense attention library.")
    return src, "built-pinned-release", None


def platform_torch_import(temp, afs):
    helper = HERE / "check_private_hipnn.py"
    first_part = afs / "h3-hipnn/hipnn-dtk2604.zip.part01"
    if not helper.is_file() or not first_part.is_file():
        return "import torch\n"
    source = helper.read_bytes()
    require(hashlib.sha256(source).hexdigest() == "0c9c29029f11aca0f2375ac8d267f40f4fb503b50a2634204384ab6c01042b0d",
            "Private HIPNN binding helper differs")
    checked = temp / "checked_hipnn.py"
    checked.write_bytes(source)
    return f"""from pathlib import Path
import json, tempfile
_hipnn = runpy.run_path({str(checked)!r})
def _emit_hipnn(stage, **details):
    print("H3_HIPNN", json.dumps(dict(stage=stage, **details)), flush=True)
_existing = _hipnn["noload"]("libhipnn.so")
_loaded = _hipnn["hipnn_objects"]()
if _existing is not None or _loaded:
    _emit_hipnn("using_loaded_hipnn", loaded_hipnn=_loaded, bare_name_loaded=_existing is not None)
    import torch
else:
    _hipnn_work = Path(tempfile.mkdtemp(prefix="hipnn-", dir={str(temp)!r}))
    _bridge, _expected = _hipnn["bind_private"](Path({str(afs)!r}), _hipnn_work, _emit_hipnn)
    import torch
    _miopen = _hipnn["noload"]("libMIOpen.so.1")
    if _miopen is None:
        raise RuntimeError("Missing MIOpen after importing vendor torch")
    _hipnn["require_private"](_miopen, _expected, "miopen_dependency", _emit_hipnn)
"""


def image_native_preload(restored, native_files):
    # Keep the original archive's order. qk-fp32-v1 also contains older builds
    # with the same filenames as the selected InfiniOp and InfiniCore API.
    selected = (
        "qk-fp32-v1/lib/libinfinirt.so",
        "gemm-lengths-v1/lib/libinfiniop.so",
        "qk-fp32-v1/lib/libinfiniccl.so",
        "pylib/flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so",
        "attention-identity-default-v1/lib/libinfinicore_cpp_api.so",
    )
    expected = [str(restored / relative) for relative in selected]
    require(native_files == expected, "Unexpected native library order in the activation script")
    # restored_tree verifies the other three against the preliminary seal.
    for index, checksum in ((0, "1993bdeba63c137758fc2cb9d8ae772d6fdeb94999de260373ab52e1f4c7a467"),
                            (2, "81183241721bbacca06afa8a269ec3c2bbe80a09f74527a6690d53d4a35d2bf3")):
        require(digest(Path(expected[index])) == checksum, f"Sealed library differs: {selected[index]}")
    return f"""import ctypes, os, torch
class LinkMap(ctypes.Structure):
    _fields_ = [("addr", ctypes.c_void_p), ("name", ctypes.c_char_p)]
_dlinfo = ctypes.CDLL(None).dlinfo
_dlinfo.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.POINTER(LinkMap))]
_dlinfo.restype = ctypes.c_int
_loaded = []
for _expected in {expected!r}:
    _name = os.path.basename(_expected)
    _handle = ctypes.CDLL(_name, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
    _mapping = ctypes.POINTER(LinkMap)()
    if _dlinfo(_handle._handle, 2, ctypes.byref(_mapping)) or not _mapping or not _mapping.contents.name:
        raise RuntimeError("Could not determine the loaded object for " + _name)
    _actual = os.fsdecode(_mapping.contents.name)
    if not os.path.samefile(_expected, _actual):
        raise RuntimeError(f"Expected {{_expected}}; loader selected {{_actual}}")
    _loaded.append(_handle)
    print("H3_IMAGE_LIBRARY", _name, os.path.realpath(_actual), flush=True)
"""


@lru_cache(maxsize=8)
def processor_dependencies(temp, afs):
    """Unpack the pinned CPython wheels into this replay's private work directory."""
    relative = Path("h3-processor/processor-deps.zip")
    archive = next((p for p in (afs / relative, HERE.parent / relative, HERE / relative.name)
                    if p.is_file()), None)
    require(archive is not None, f"Missing {relative} in the private replay inputs")
    expected = "98bc87c9836b832b3f63d990a4df88e239de0b80931e8d3280cb2020049a3119"
    require(digest(archive) == expected, f"Processor dependency archive differs: {archive}")
    # The scheduler can place a child of the job's scratch on a separate mount.
    # Every caller gets a private directory and only completed extractions are cached.
    site = Path(tempfile.mkdtemp(prefix="processor-site-", dir=temp))
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(site)
    print("H3_PROCESSOR_DEPS", archive.name, expected, flush=True)
    return site


def platform_script(temp, entry, restored, env, *, image_libraries=False):
    # Use the verified project's own Python packages even when the platform
    # launcher does not place PYTHONPATH on the child interpreter's sys.path.
    paths = [str(entry.parent)]
    for value in env.get("PYTHONPATH", "").split(os.pathsep):
        if value and Path(value).resolve().is_relative_to(restored) and Path(value).is_dir():
            paths.append(value)
    packaging = HERE/"packaging-26.3-py3-none-any.whl"
    if packaging.is_file():
        require(digest(packaging)=="d7193f7c8e4e93f444fde0262bf90af30e16fa0ad0ad44cb553c87339b23cd1c",
                "Supplementary packaging wheel differs from the release")
        paths.append(str(packaging))
    paths.append(str(processor_dependencies(temp, Path(env["IFAB_AFS_HOME"]))))
    base_site = temp/"platform-base-site"
    archive = Path(env["IFAB_AFS_HOME"])/"h3-python-base/cp311-base.zip"
    if not base_site.is_dir():
        bundles = [(archive,"82dca9753f463ae30f7db0a8bb22db1ebeda29040877d3caeff21c29751fcada"),
                   (HERE/"audio-ffi.zip","ac1739d7a76a9b4b4ff56b230b35f6406ddd38ccde2e80dd1ced4b3651c5343b")]
        for file, expected in bundles:
            require(digest(file)==expected, f"Supplementary CPython archive differs: {file.name}")
            with zipfile.ZipFile(file) as bundle:
                bundle.extractall(base_site)
    native_dirs = [Path(p) for p in env.get("LD_LIBRARY_PATH","").split(os.pathsep)
                   if p and Path(p).resolve().is_relative_to(restored)]
    native_files = []
    for name in ("libinfinirt.so","libinfiniop.so","libinfiniccl.so",
                 "flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so","libinfinicore_cpp_api.so"):
        found = next((p/name for p in native_dirs if (p/name).is_file()), None)
        if found is not None:
            native_files.append(str(found))
    script = temp / ("launch_" + entry.name)
    preload = ""
    if image_libraries:
        paths.append(str(base_site))
        if entry.name == "minimax_h3.py":
            preload = image_native_preload(restored, native_files)
    elif entry.name == "minimax_h3.py":
        # The platform selects its own interpreter environment. Restore only the
        # application's sealed paths and per-job caches before importing torch.
        app_keys = (
            "H3_ROOT", "INFINI_ROOT", "FA_SO_PATH", "FLASH_ATTN_2_CUDA_SO",
            "H3_DENSE_TILE_LIBRARY", "HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
            "TMPDIR", "TRITON_CACHE_DIR", "TRITON_CACHE_MANAGER", "TORCH_EXTENSIONS_DIR",
            "MIOPEN_CUSTOM_CACHE_DIR", "XDG_CACHE_HOME",
        )
        app_env = {key: env[key] for key in app_keys if key in env}
        afs = Path(env["IFAB_AFS_HOME"])
        bundle_dir = next((p for p in (afs/"h3-dtk2604", afs/"first-stage/h3-dtk2604")
                           if (p/"compat.zip.part01").is_file()), None)
        compat = HERE/"dtk26-compat.zip"
        private_dtk = bool(bundle_dir or compat.is_file())
        if private_dtk:
            loader = "libh3_release_compat.so"
            payload = compat.read_bytes() if not bundle_dir else b""
            expected = "55294adf070d4090eb9c37b79f9bafa0479456947e286c922508daabb9bce441"
            if bundle_dir:
                loader = "libh3_original_dependencies.so"
                expected = "f8ca5fb24b7e64bbd4d3070a9b238a9297d5b3be8303f3cb1ae791fac761a25c"
                payload = b"".join((bundle_dir/f"compat.zip.part{i:02}").read_bytes() for i in range(1, 5))
            require(hashlib.sha256(payload).hexdigest()==expected, "DTK user-space library bundle hash differs")
            vendor_dir = restored/"portable-dtk"
            vendor_dir.mkdir(exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(payload)) as package:
                package.extractall(vendor_dir)
            # One normal RUNPATH resolves the SONAMEs against the sealed directory
            # layout; the original InfiniCore, InfiniLM and kernel files stay intact.
            vendor_files = [str(vendor_dir/loader)]
        else:
            vendor_dir = Path("/opt/dtk/cuda/cuda/lib64")
            vendor_files = [str(vendor_dir/name) for name in
                            ("libcudart.so.12","libcublasLt.so.12","libcublas.so.12","libcudnn.so.8")]
        preload = ("import ctypes, os\n"
                   f"os.environ.update({app_env!r})\n"
                   + platform_torch_import(temp, afs)
                   + f"_dtk_files = {vendor_files!r}\n"
                   "_dtk = []\n"
                   "for file in _dtk_files:\n"
                   "    try:\n"
                   "        with open(file, 'rb') as library: library.read(4)\n"
                   "        _dtk.append(ctypes.CDLL(file, mode=ctypes.RTLD_GLOBAL))\n"
                   "        print('DTK compatibility library loaded:', file, flush=True)\n"
                   "    except OSError as exc:\n"
                   "        print('DTK compatibility library unavailable:', file, repr(exc), flush=True)\n"
                   + ("        from pathlib import Path\n"
                      "        for dep in sorted(Path(file).parent.glob('lib*.so*')):\n"
                      "            if str(dep) == file: continue\n"
                      "            try: ctypes.CDLL(str(dep))\n"
                      "            except OSError as err: print('DTK dependency:', dep.name, str(err), flush=True)\n"
                      "        for name in ['libgalaxyhip.so.5','libhipblas.so.2','librocblas.so.4','libhipblaslt.so.0','libMIOpen.so.1']:\n"
                      "            try: ctypes.CDLL(name); print('Platform library available:', name, flush=True)\n"
                      "            except OSError as err: print('Platform dependency:', name, str(err), flush=True)\n"
                      "        raise\n" if private_dtk else "") +
                   f"_libraries = {native_files!r}\n"
                   "_loaded = []\n"
                   "for file in _libraries:\n"
                   "    try:\n"
                   + ("        _loaded.append(ctypes.CDLL(file, mode=os.RTLD_NOW | os.RTLD_NOLOAD))\n"
                      if private_dtk else "        _loaded.append(ctypes.CDLL(file, mode=ctypes.RTLD_GLOBAL))\n") +
                   "    except OSError as exc:\n"
                   "        print('Sealed library load:', file, str(exc), flush=True)\n"
                   + ("        raise\n" if private_dtk else "        break\n"))
    script.write_text("import importlib.util, runpy, sys\n"
                      f"sys.path[:0] = {list(dict.fromkeys(paths))!r}\n"
                      + ("" if image_libraries else f"sys.path.append({str(base_site)!r})\n")
                      + f"sys.argv[0] = {str(entry)!r}\n"
                      + preload +
                      "try:\n"
                      f"    runpy.run_path({str(entry)!r}, run_name='__main__')\n"
                      "except ImportError as exc:\n"
                      "    base = 'packaging numpy PIL psutil yaml requests tqdm filelock fsspec regex tokenizers "
                      "typing_extensions huggingface_hub safetensors transformers accelerate diffusers av'.split()\n"
                      "    print('Unavailable imports:', [n for n in base if importlib.util.find_spec(n) is None], flush=True)\n"
                      "    if '.so' in str(exc):\n"
                      "        import ctypes, os\n"
                      f"        libs = {native_files!r}\n"
                      "        for name in ['libamdhip64.so','libgalaxyhip.so.5','libcudart.so.12',"
                      "'libcublas.so.12','libcublasLt.so.12','libcudnn.so.8','librccl.so.1',*libs]:\n"
                      "            try:\n"
                      "                ctypes.CDLL(name); print('Loader OK:', name, flush=True)\n"
                      "            except OSError as err:\n"
                      "                print('Loader error:', name, str(err), flush=True)\n"
                      "        print('Sealed library dirs in child LD_LIBRARY_PATH:', "
                      "sum(os.path.dirname(n) in os.getenv('LD_LIBRARY_PATH','').split(os.pathsep) for n in libs),"
                      "'of', len(libs), flush=True)\n"
                      "    raise\n", encoding="utf-8")
    return script


def main(temp):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case", nargs="?", choices=("pod","historical"), default="historical")
    p.add_argument("mode", nargs="?", choices=("native","reference","compare"), default="native")
    p.add_argument("--team", choices=["ljy060802","Entropic"], default="ljy060802")
    p.add_argument("--platform-runtime", action="store_true")
    p.add_argument("--image-libraries", action="store_true",
                   help="use the SSH image's DTK and PyTorch with the sealed project libraries")
    deployment_opts = p.add_mutually_exclusive_group()
    deployment_opts.add_argument("--release", type=Path)
    deployment_opts.add_argument("--restored", type=Path)
    for key in ("model","image","output","native-dir","reference-dir"):
        p.add_argument("--"+key, type=Path)
    args = p.parse_args()
    args.platform_runtime = args.platform_runtime or args.image_libraries
    job = os.environ.get("IFAB_OUTPUT_DIR")
    afs = os.environ.get("IFAB_AFS_HOME")
    if not afs and job and Path(job).parent.name=="outputs":
        afs = str(Path(job).resolve().parent.parent)
    require(afs, "Missing the current account's AFS path")
    afs = Path(afs).resolve()
    require(args.output or job, "Set --output or IFAB_OUTPUT_DIR")
    out = ((args.output or Path(job))/f"{args.case}-{args.mode}-{uuid.uuid4().hex[:8]}").resolve()
    if args.restored:
        require(out.is_relative_to(afs) or (job and out.is_relative_to(Path(job).resolve())),
                "Use the current account's AFS or its job output directory.")
    out.mkdir(parents=True, exist_ok=False)
    spec = profile(args.case)
    purpose = "historical performance regression" if args.case=="historical" else "preliminary guide 576x384"
    result = dict(profile=spec, purpose=purpose, mode=args.mode, release=PIN, stage="preflight", media_verified=False)
    if args.team:
        result["account"]=args.team
    state = out/"run.json"
    def mark(stage):
        result["stage"] = stage
        save(state,result)
        print("H3_PRELIMINARY",purpose,stage,str(out),flush=True)
    mark("preflight")
    try:
        release = args.release.resolve() if args.release else next((x for x in
                   (HERE,Path.cwd(),afs/"MiniMaxH3_On_Hygon",afs/"h3/MiniMaxH3_On_Hygon")
                   if (x/".git").exists() and (x/"start_bw1000.sh").is_file()),None)
        mark("checking-deployment")
        src, deployment, envfile = (restored_tree(args.restored) if args.restored else source_tree(afs,release,args.team))
        result.update(deployment=deployment,source=str(src))
        mark("deployment-confirmed")
        if args.restored:
            result.update(deployment=deployment,restoration_receipt_sha256=digest(args.restored/"restore-receipt.json"))
            mark("restored-artifacts-verified")
        receipt = afs/"h3-runtime-20261126/runtime.json"
        details = {}
        r = {"environment": {}}
        python = sys.executable
        if args.platform_runtime:
            require(args.restored, "Use the platform runtime with a verified restored tree.")
            current = platform_runtime()
            require(current["passed"], f"Platform Python and hardware differ: {current}")
            result["platform_runtime"] = current
            python = sys.executable if args.image_libraries else "python3"
            r["environment"] = {k:os.environ[k] for k in ("PYTHONPATH","LD_LIBRARY_PATH") if k in os.environ}
        elif not envfile or args.restored:
            r,details = bootstrap(receipt)
            python = r["python"]
            result["runtime_receipt_sha256"] = digest(receipt)
        env = {k:v for k,v in os.environ.items() if not k.startswith(("H3_","INFINICORE_","INFINILM_")) and
               k not in ("FA_SO_PATH","FLASH_ATTENTION_FAST_SOFTMAX","INFINI_ROOT","PYTHONPATH","LD_LIBRARY_PATH")}
        env.update(r["environment"], PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        cli = src/"InfiniLM/examples/minimax_h3.py"
        comparator = cli.with_name("minimax_h3_compare.py")
        require(digest(cli,True)==INDEX_CLI and digest(comparator,True)==INDEX_COMPARE,
                "Generation or comparison entry differs from the pinned release.")
        validator = next((x for x in ([release/"verify_pod_video.py"] if release else [])+
                          [HERE/"verify_pod_video.py"] if x.is_file()),None)
        if validator is None:
            # Standalone web submission includes the pinned preliminary PyAV decoder.
            import base64, zlib
            validator = temp/"verify_pod_video.py"
            validator.write_bytes(zlib.decompress(base64.b64decode(PINNED_DECODER)))
        require(validator and digest(validator,True)==INDEX_VERIFY, "Supply the pinned verify_pod_video.py.")
        candidates = [args.model] if args.model else [Path("/public/home/aclsylqidf/shared/MiniMax-H3"),
                                                      Path("/root/private_data/shared/MiniMax-H3")]
        model = None
        for candidate in candidates:
            try:
                identity = checkpoint(candidate)
                if identity:
                    model = candidate.resolve()
                    result["model_layout"] = identity
                    break
            except (FileNotFoundError,PermissionError):
                continue
        require(model is not None, "Original FL2VA index and four component weight directories are required.")
        artifact_root = Path(envfile).parent if envfile else afs/"h3"
        image = args.image or next((x for x in ([release/"assets/first_frame.png"] if release else [])+
                 [artifact_root/"assets/first_frame.png",HERE/"first_frame.png",artifact_root/"diagnostics/puppy-native-v2/input.png"] if x.is_file()),None)
        if not image and (HERE/"first_frame.png.gz").is_file():
            import gzip
            image = temp/"first_frame.png"
            with gzip.open(HERE/"first_frame.png.gz","rb") as gz:
                image.write_bytes(gz.read(1899936))
        require(image and digest(image)==IMAGE, "Original dog image with the pinned SHA256 required.")
        result.update(deployment=deployment, model=str(model))
        if not envfile:
            require(digest(src/"InfiniLM/python/infinilm/multimodal/_h3_defaults.py", True)==DEFAULTS,
                    "Pinned release defaults differ")
            py_paths = [src/"InfiniLM/python",src/"InfiniCore/python",src/"third_party/diffusers/src",
                        src/"ninetoothed/src",src/"tools"]
            env["PYTHONPATH"] = os.pathsep.join([*(str(x) for x in py_paths),env.get("PYTHONPATH","")]).rstrip(os.pathsep)
            env["INFINI_ROOT"] = str(src/".infini")
            env["LD_LIBRARY_PATH"] = str(src/".infini/lib")+os.pathsep+env.get("LD_LIBRARY_PATH","")
        # Re-enter the exact era-specific overlay only after its seal and native files match.
        if envfile:
            loader = """set -eo pipefail
source "$1"
if [[ -f "$IFAB_AFS_HOME/h3/runtime-shared-v1.ready" ]]; then
  tar -xf "$IFAB_AFS_HOME/h3/runtime-shared-v1.tar" -C "$2"
  export PYTHONPATH="$2/pylib-shared-v1:${PYTHONPATH:-}"
fi
export H3_SEALED_INTERPRETER="$(command -v python3)"
env -0 > "$3"
"""
            env["IFAB_AFS_HOME"] = str(afs if args.restored else artifact_root.parent)
            if args.restored:
                # The portable bundle has already expanded Python dependencies.
                loader = 'set -eo pipefail\nsource "$1"\nenv -0 > "$3"'
                if args.platform_runtime:
                    # The platform launcher already selected the verified HIP environment.
                    # Supply its actual values to the portable overlay's DTK selector.
                    activation = temp/"platform-hip-env.sh"
                    activation.write_text("# Selected platform Python and HIP environment\n" + "".join(
                        f"export {k}={shlex.quote(v)}\n" for k,v in r["environment"].items()))
                    env["H3_DTK_ENV"] = str(activation)
            captured = temp/"environment"
            subprocess.run(["bash","-c",loader,"h3-prelim",envfile,str(temp),str(captured)],env=env,check=True)
            env = dict(os.fsdecode(item).split("=",1) for item in captured.read_bytes().split(b"\0") if item)
            if args.restored and not args.platform_runtime:
                apply_bootstrap_paths(env,r,details)
            elif not args.restored:
                python = env.pop("H3_SEALED_INTERPRETER")
            captured.unlink()
            # Model generation writes evidence to the new job. All persistent bytecode/
            # compiler caches go to the current account's job, including when the old mount is read-only.
            cache = temp if args.restored else out
            env.update(TRITON_CACHE_DIR=str(cache/"triton"), TMPDIR=str(temp), PYTHONDONTWRITEBYTECODE="1",
                       TORCH_EXTENSIONS_DIR=str(cache/"extensions"), MIOPEN_CUSTOM_CACHE_DIR=str(cache/"miopen"))
            if args.restored:
                env.update(XDG_CACHE_HOME=str(temp/"cache"),HF_HOME=str(temp/"hf"))
                if args.platform_runtime and args.mode == "native":
                    # restored_tree already checked the dense kernel's digest.
                    # The original defaults look it up in LD_LIBRARY_PATH.
                    dense = args.restored.resolve() / "attention-identity-default-v1/lib/libh3_dense_attention.so"
                    env["H3_DENSE_TILE_LIBRARY"] = str(dense)
            env["IFAB_AFS_HOME"] = str(afs)
        def execute(argv, log):
            with (out/log).open("w",encoding="utf-8") as fh:
                if args.platform_runtime:
                    entry = Path(argv[0])
                    if args.image_libraries:
                        wrapper = platform_script(temp, entry, args.restored.resolve(), env, image_libraries=True)
                    else:
                        wrapper = platform_script(temp, entry, args.restored.resolve(), env)
                    argv = [wrapper, *argv[1:]]
                cmd = [python,*([] if args.platform_runtime else ["-u"]),*map(str,argv)]
                started = time.monotonic()
                with subprocess.Popen(cmd,cwd=src,env=env,stdout=fh,stderr=subprocess.STDOUT) as child:
                    while True:
                        try:
                            rc = child.wait(timeout=15)
                            if rc:
                                raise subprocess.CalledProcessError(rc,cmd)
                            break
                        except subprocess.TimeoutExpired:
                            with (out/log).open("rb") as progress:
                                size = progress.seek(0,os.SEEK_END)
                                progress.seek(max(0,size-3000))
                                lines = progress.read().decode("utf-8","replace").splitlines()
                            update = {"process":log, "elapsed_seconds":int(time.monotonic()-started),
                                      "log_bytes":size,"last_log_line":lines[-1][-300:] if lines else ""}
                            result["last_observation"] = update
                            save(state,result)
                            print("H3_PROGRESS",json.dumps(update,ensure_ascii=False),flush=True)
        check_runtime = """import json, pathlib, sys, torch
n=torch.cuda.device_count()
arches=[torch.cuda.get_device_properties(i).gcnArchName.split(':')[0] for i in range(n)]
print(json.dumps(dict(torch=torch.__version__,hip=torch.version.hip,n=n,arches=arches,origin=torch.__file__)))
if not (sys.version_info[:2]==(3,11) and n==8 and arches==['gfx936']*8 and torch.version.hip=='6.3.26093' and
        str(torch.__version__)=='2.9.0' and (not sys.argv[1] or pathlib.Path(torch.__file__).resolve()==pathlib.Path(sys.argv[1]).resolve())):
    raise SystemExit('Current job backend differs from the validated bootstrap receipt')
for i in range(8):
    if (torch.ones(1,device='cuda:'+str(i),dtype=torch.bfloat16)+1).item()!=2:
        raise SystemExit('BF16 addition failed on device '+str(i))
"""
        try:
            if args.platform_runtime:
                runtime_script = temp/"check_runtime.py"
                runtime_script.write_text(check_runtime, encoding="utf-8")
                execute([runtime_script,""],"runtime.log")
            else:
                execute(["-c",check_runtime,details.get("module","")],"runtime.log")
        except (FileNotFoundError,subprocess.CalledProcessError):
            if args.restored or not envfile or not receipt.is_file():
                raise
            r,details = bootstrap(receipt)
            python = r["python"]
            apply_bootstrap_paths(env,r,details)
            result["runtime_receipt_sha256"] = digest(receipt)
            execute(["-c",check_runtime,details["module"]],"runtime-bootstrap.log")
        if args.mode=="compare":
            media = []
            for name,directory in (("native",args.native_dir),("reference",args.reference_dir)):
                require(directory, f"Supply --{name}-dir for this exact case.")
                old = json.loads((directory/"run.json").read_text())
                video = (directory/"output.mp4").resolve()
                require(old.get("stage")=="verified" and old.get("media_verified") and old["profile"]==spec and
                        old["mode"]==name and old["release"]==PIN and old["model"]==str(model) and
                        old["deployment"]==deployment and old["output_sha256"]==digest(video),
                        f"{name} result is unverified or belongs to another run configuration.")
                media.append(video)
            mark("comparing")
            execute([comparator,"--tasks","fl2va","--model-path",model,"--reference-fl2va-video",media[1],
                     "--infinilm-fl2va-video",media[0],"--output-dir",out/"comparison"],"comparison.log")
            mark("compared")
            return
        outvideo = out/"output.mp4"
        flags = ["--text",spec["prompt"],"--first-frame",str(image.resolve()),"--gpus","0,1,2,3,4,5,6,7",
                 "--steps",str(spec["steps"]),"--seed","42","--num-frames","124","--width",str(spec["width"]),
                 "--height",str(spec["height"]),"--output",str(outvideo)]
        if args.mode=="reference":
            flags += ["--legacy"]
            flags += (["--legacy-memory-fraction","0.4"] if args.case=="historical" else
                      ["--legacy-text-gpus","0,1,2,3","--legacy-transformer-gpus","4,5,6,7"])
        result["cli_args"] = ["fl2va","--model-path",str(model),*flags]
        mark("generating")
        execute([cli,*result["cli_args"]],"generation.log")
        mark("decoding")
        # Call the same release decoder for both profiles with their distinct dimensions.
        save(out/"profile.json",spec)
        check = """import json,runpy,sys
from pathlib import Path
script,video,profile,output=map(Path,sys.argv[1:])
r=runpy.run_path(str(script))['inspect'](video,json.loads(profile.read_text()))
output.write_text(json.dumps(r,indent=2));sys.exit(0 if r['passed'] else 1)
"""
        if args.platform_runtime:
            decode_script = temp/"check_video.py"
            decode_script.write_text(check, encoding="utf-8")
            decoder = [decode_script]
        else:
            decoder = ["-c",check]
        execute([*decoder,validator,outvideo,out/"profile.json",out/"media.json"],"decode.log")
        result.update(media_verified=True,output_sha256=digest(outvideo))
        mark("verified")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        mark("incomplete")
        raise


if __name__=="__main__":
    # The scheduler provides a private writable project workspace for temporary files.
    scratch_root = Path.cwd() if os.environ.get("IFAB_OUTPUT_DIR") else None
    print("H3_WORKSPACE", str(scratch_root or tempfile.gettempdir()), flush=True)
    try:
        scratch_dir = tempfile.TemporaryDirectory(prefix="prelim-repro-", dir=scratch_root)
    except PermissionError:
        if not os.environ.get("IFAB_OUTPUT_DIR"):
            raise
        output_dir = Path(os.environ["IFAB_OUTPUT_DIR"])
        output_dir.mkdir(parents=True, exist_ok=True)
        scratch_dir = tempfile.TemporaryDirectory(prefix="prelim-repro-", dir=output_dir)
    with scratch_dir as scratch:
        main(Path(scratch))
