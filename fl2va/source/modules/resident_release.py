"""Install the resident decoder and select its native CLI within a verified platform replay."""
from pathlib import Path
import shutil
import sys
import tempfile

from run_native import digest, HERE, REPLAY


BASE_CLI = "c3c81d471ffbb1fb35fa4ae6077c1bf380a31e26650a9fc7274532d2e18207f7"
BASE_WARMUP = "0ce00fafa7cf3d210fd1df4973f6470e8e4ccf91a22043872a5e0e45bed399df"
BASE_DECODER = "9520400a4faa4154b0c44b4f2cfd3b0fdea36afdca119ff139cd413b559dbbb0"
SOURCES = {
    "minimax_h3.py": "f48fa5bb7cffd3adecd68984e4c27f6547708e4a04cd79bd6697c9bb70c4e8dc",
    "minimax_h3_vae_parallel.py": "0dd93266395064c556dfc299da61eabfcc96315101d88fa9fb907986ba2f0e46",
    "_h3_decoder_residency.py": "6ec2836e99c90320600bdc2c8b632006ebde4842f3e2a5c254652c1403cf0351",
}


def install(tree):
    modules = tree / "attention-identity-default-v1/python/infinilm/multimodal"
    cli = tree / "h3-extreme/InfiniLM/examples/minimax_h3.py"
    for path, expected in ((cli, BASE_CLI), (modules / "_h3_warmup.py", BASE_WARMUP),
                           (modules / "minimax_h3_vae_parallel.py", BASE_DECODER)):
        if not path.resolve().is_relative_to(tree) or digest(path) != expected:
            raise ValueError(f"Unexpected original source: {path}")
    for name, expected in SOURCES.items():
        if digest(HERE / name) != expected:
            raise ValueError(f"Unexpected resident decoder source: {name}")
    resident = cli.parent / "resident"
    resident.mkdir()
    for name, expected in SOURCES.items():
        target = (resident if name == cli.name else modules) / name
        if target.is_symlink():
            raise ValueError(f"Unexpected source symlink: {target}")
        shutil.copyfile(HERE / name, target)
        if digest(target) != expected:
            raise IOError(f"Incomplete source installation: {target}")


def main():
    scheduler = Path(sys.argv.pop(1)).resolve(strict=True)
    if digest(scheduler) != REPLAY or sys.argv[2] != "native":
        raise ValueError("Expected the verified native platform replay")
    sys.path.insert(0, str(scheduler.parent))
    import replay_puppy
    if Path(replay_puppy.__file__).resolve() != scheduler:
        raise ValueError("Unexpected platform replay location")
    platform_script = replay_puppy.platform_script

    def launch(folder, entry, restored, env):
        if entry == restored / "h3-extreme/InfiniLM/examples/minimax_h3.py":
            if digest(entry) != BASE_CLI:
                raise ValueError("The original CLI differs from the restoration receipt")
            entry = entry.parent / "resident" / entry.name
            if digest(entry) != SOURCES[entry.name]:
                raise ValueError("The installed native CLI differs from the release")
        return platform_script(folder, entry, restored, env)

    replay_puppy.platform_script = launch
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        replay_puppy.main(Path(tmp))


if __name__ == "__main__":
    main()
