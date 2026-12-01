"""Check HIPNN binding, MIOpen handles and convolution in one fresh platform Python."""

import ctypes as ct
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile


ZIP_NAME = "hipnn-dtk2604.zip"
ZIP_SHA = "0c72eb8bdd1ffc26fa193fe37374c68ac8b0e5b5597767dcbcd3e7cb728e6a3d"
PARTS = (
    (8388608, "9b79d4188c513e9a5ff63734a3255b069dd2d08109a25a5bea64e44154c311dc"),
    (8388608, "c0ad2e7e5f2f80e22149acaf1103e443c99d08c5f0e5f86b3e0340a37a7b04a0"),
    (8388608, "7b2a7b35bb1229fa1de676724ef299ccb03d6c05e040e55935467820e31e9ca7"),
    (8388608, "ddd0e9432878278b89bb51b1dd5fdb1205c07d7f5fd050740c189d7ee7d87c47"),
    (2215121, "8d6bbe3e6dabf45b200ddea0176c6dd2775dae8c3538d90d1801d6e2c91041d9"),
)
MEMBERS = {
    "libhipnn.so": (83436984, "a9cb5283077bee53a6961031795b048bf0b3cccad165ba1e36d34cc55f7c89c6"),
    "kernel_asm.hipfb": (28888128, "5dfaca8e481317c8abe76f4c27f84cbce883f020a63cdb18ed6bbe8819515242"),
    "kernel_hip.hipfb": (114403552, "bbdcbcfda11a12ff46858581dbaa9496219e84fa8eddfd9702dd4ee3c17513f2"),
    "libh3_hipnn_package.so": (8968, "9f954afe73b1013998555c32e9f3dbfd071177478149e0b0008979aa48f6e7cf"),
}
PACKAGE_DIR = Path("dtk-26.04/lib")


def unpack(parts_dir, work):
    """Verify both the transport and the exact files before mapping any native code."""
    archive = work / ZIP_NAME
    total = hashlib.sha256()
    with archive.open("xb") as dest:
        for i, (size, digest) in enumerate(PARTS, 1):
            part = parts_dir / f"{ZIP_NAME}.part{i:02}"
            # Read one additional byte to detect an oversized or replaced part.
            with part.open("rb") as src:
                data = src.read(size + 1)
            if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Part failed verification: {part.name}")
            dest.write(data)
            total.update(data)
    if total.hexdigest() != ZIP_SHA:
        raise ValueError("Assembled ZIP digest differs")
    libdir = work / PACKAGE_DIR
    libdir.mkdir(parents=True)
    with zipfile.ZipFile(archive) as pack:
        expected = sorted((PACKAGE_DIR / name).as_posix() for name in MEMBERS)
        if sorted(pack.namelist()) != expected:
            raise ValueError("Unexpected archive member list")
        for name, (size, digest) in MEMBERS.items():
            info = pack.getinfo((PACKAGE_DIR / name).as_posix())
            if info.file_size != size:
                raise ValueError(f"Size differs: {name}")
            sha = hashlib.sha256()
            with pack.open(info) as src, (libdir / name).open("xb") as dst:
                for block in iter(lambda: src.read(1 << 20), b""):
                    dst.write(block)
                    sha.update(block)
            if sha.hexdigest() != digest:
                raise ValueError(f"Digest differs: {name}")
    return libdir


def scratch(afs):
    # The platform allocates its job-private, node-local workspaces under /dev/shm.
    candidates = [os.environ.get(k) for k in ("LOCAL_SCRATCH", "SLURM_TMPDIR", "TMPDIR")]
    candidates += [str(Path.cwd()), "/dev/shm"]
    errors = []
    for raw in dict.fromkeys(x for x in candidates if x):
        parent = Path(raw).resolve()
        if not parent.is_relative_to("/dev/shm") or parent.is_relative_to(afs):
            continue
        try:
            if shutil.disk_usage(parent).free < 300 << 20:
                raise OSError("Less than 300 MiB available")
            return tempfile.TemporaryDirectory(prefix="h3-private-hipnn-", dir=parent)
        except OSError as exc:
            errors.append(str(exc))
    raise RuntimeError(f"No writable node-local workspace: {errors}")


def noload(name):
    try:
        return ct.CDLL(str(name), mode=os.RTLD_NOW | os.RTLD_NOLOAD)
    except OSError:
        return None


class DlInfo(ct.Structure):
    _fields_ = [("fname", ct.c_char_p), ("base", ct.c_void_p),
                ("sname", ct.c_char_p), ("symbol", ct.c_void_p)]


def provider(handle, symbol):
    dladdr = ct.CDLL(None).dladdr
    dladdr.argtypes = [ct.c_void_p, ct.POINTER(DlInfo)]
    dladdr.restype = ct.c_int
    info = DlInfo()
    if not dladdr(ct.cast(getattr(handle, symbol), ct.c_void_p), ct.byref(info)) or not info.fname:
        raise RuntimeError(f"Could not resolve owner of {symbol}")
    return os.fsdecode(info.fname)


def hipnn_objects():
    # glibc x86_64 dl_phdr_info starts with dlpi_addr and dlpi_name.
    class Header(ct.Structure):
        _fields_ = [("address", ct.c_void_p), ("name", ct.c_char_p)]

    paths = []
    callback_type = ct.CFUNCTYPE(ct.c_int, ct.POINTER(Header), ct.c_size_t, ct.c_void_p)

    @callback_type
    def collect(info, size, data):
        if size >= ct.sizeof(Header) and info.contents.name:
            path = os.fsdecode(info.contents.name)
            name = os.path.basename(path)
            if name == "libhipnn.so" or name.startswith("libhipnn.so."):
                paths.append(path)
        return 0

    iterate = ct.CDLL(None).dl_iterate_phdr
    iterate.argtypes = [callback_type, ct.c_void_p]
    iterate.restype = ct.c_int
    if iterate(collect, None) != 0:
        raise RuntimeError("Could not enumerate loaded libraries")
    return paths


def require_private(handle, expected, stage, emit):
    origin = provider(handle, "hipnnCreate")
    paths = hipnn_objects()
    emit(stage, origin=origin, loaded_hipnn=paths)
    if len(paths) != 1 or not all(os.path.normpath(p) == str(expected) for p in (origin, paths[0])):
        raise RuntimeError(f"{stage}: HIPNN is not uniquely bound to the verified private copy")


def require_unloaded(emit, stage):
    existing = noload("libhipnn.so")
    paths = hipnn_objects()
    owner = provider(existing, "hipnnCreate") if existing is not None else None
    emit(stage, torch_imported="torch" in sys.modules, existing_owner=owner, loaded_hipnn=paths)
    if existing is not None or paths:
        raise RuntimeError("HIPNN is already loaded; original library remains in use")


def bind_private(afs, work, emit):
    """Keep the provider handles alive and bind the verified HIPNN before torch."""
    require_unloaded(emit, "before_binding")
    magma = None
    blas = noload("librocblas.so.4")
    if blas is None:
        spec = importlib.util.find_spec("torch")
        if spec is None or not spec.origin:
            raise RuntimeError("Vendor torch package was not found")
        path = Path(spec.origin).parent / "lib/libmagma.so"
        magma = ct.CDLL(str(path), mode=os.RTLD_NOW | os.RTLD_GLOBAL)
        emit("magma_loaded", path=str(path), origin=provider(magma, "magma_init"))
        require_unloaded(emit, "after_magma")
        blas = noload("librocblas.so.4")
    hip = noload("libgalaxyhip.so.5")
    if blas is None or hip is None:
        raise RuntimeError("Private HIPNN requires mapped librocblas.so.4 and libgalaxyhip.so.5")
    emit("hipnn_dependencies", rocblas=provider(blas, "rocblas_create_handle"),
         hip=provider(hip, "hipGetDeviceCount"))
    libdir = unpack(afs / "h3-hipnn", work)
    expected = libdir / "libhipnn.so"
    emit("verified_package", archive_sha256=ZIP_SHA, directory=str(libdir))
    bridge = ct.CDLL(str(libdir / "libh3_hipnn_package.so"), mode=os.RTLD_NOW | os.RTLD_GLOBAL)
    named = noload("libhipnn.so")
    if named is None:
        raise RuntimeError("Private helper did not establish libhipnn.so binding")
    require_private(named, expected, "bare_name_binding", emit)
    return (magma, blas, hip, bridge), expected


def check_dnn(expected, emit):
    emit("import_torch")
    import torch
    miopen = noload("libMIOpen.so.1")
    if miopen is None:
        raise RuntimeError("MIOpen is absent after importing vendor torch")
    require_private(miopen, expected, "miopen_dependency", emit)
    count = torch.cuda.device_count()
    arch = torch.cuda.get_device_properties(0).gcnArchName if count else None
    emit("device", torch=str(torch.__version__), hip=torch.version.hip, count=count, arch=arch)
    if count != 8 or arch.split(":")[0] != "gfx936":
        raise ValueError(f"Expected eight gfx936 devices, found {count} with device zero {arch}")
    handle = ct.c_void_p()
    create, destroy = miopen.miopenCreate, miopen.miopenDestroy
    create.argtypes, create.restype = [ct.POINTER(ct.c_void_p)], ct.c_int
    destroy.argtypes, destroy.restype = [ct.c_void_p], ct.c_int
    emit("miopenCreate_begin")
    rc = create(ct.byref(handle))
    emit("miopenCreate_returned", status=rc)
    if rc != 0 or not handle.value:
        raise RuntimeError(f"miopenCreate failed, status {rc}")
    rc = destroy(handle)
    emit("miopenDestroy_returned", status=rc)
    if rc != 0:
        raise RuntimeError(f"miopenDestroy failed, status {rc}")
    emit("convolution_begin")
    x = torch.ones((1, 8, 8, 8), dtype=torch.float32, device="cuda:0")
    kernel = torch.ones((8, 8, 3, 3), dtype=torch.float32, device="cuda:0")
    y = torch.ops.aten.miopen_convolution.default(x, kernel, None, [0, 0], [1, 1], [1, 1], 1, False, True)
    torch.cuda.synchronize(0)
    if y.dtype != x.dtype or tuple(y.shape) != (1, 8, 6, 6) or not bool(y.eq(72).all().item()):
        raise ValueError("Unexpected MIOpen convolution output")
    emit("convolution_verified", elements=y.numel(), value=72)


def main():
    os.environ["HIPNN_LOG_LEVEL"] = "4"
    output = Path(os.environ["IFAB_OUTPUT_DIR"])
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve()
    with (output / "private-hipnn.jsonl").open("a", encoding="utf-8", buffering=1) as log:
        def emit(stage, **details):
            line = json.dumps({"stage": stage, **details}, ensure_ascii=True)
            log.write(line + "\n")
            log.flush()
            print("H3_PRIVATE_HIPNN", line, flush=True)

        emit("started", torch_imported="torch" in sys.modules)
        try:
            require_unloaded(emit, "initial_binding")
            with scratch(afs) as directory:
                bridge, expected = bind_private(afs, Path(directory), emit)
                check_dnn(expected, emit)
                emit("passed")
        except Exception as exc:
            emit("failed", error=f"{type(exc).__name__}: {exc}")
            raise


if __name__ == "__main__":
    main()
