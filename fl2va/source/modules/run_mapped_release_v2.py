"""Generate both FL2VA profiles with file-backed DiT shards and fresh PyTorch references."""
from functools import partial
import hashlib
import os
from pathlib import Path
import re
import sys


MAPPED = "c1c40350a7b13405bfb2321602964fd14d21b2bb43b0ee03ae891d354be4bcee"
COMBINED = "bcf8a27e2f93e245c84ff0ce725d854dde633ec7363b55657cf2e55d246783d4"
REFERENCE = "ced773e1b5c6ec97749cff1a88ac6918671c605c83dca56f5740c8541b6ffd0f"


def coverage(log, tiles):
    import run_mapped_dit
    # tqdm writes the checkpoint meter without a newline on the combined output stream.
    log = re.sub(r"(Loading checkpoint shards: *\d+%\|[^\r\n]*?\[[^\r\n\]]+\])"
                 r"(?=\[h3\.residency\] \{)", r"\1\n", log)
    if tiles == [7] * 6 + [0, 0]:
        return run_mapped_dit.coverage(log, "B", "pod")
    if tiles == [14] * 8:
        return run_mapped_dit.coverage(log, "B", "historical")
    raise ValueError(f"Unexpected decoder tile layout {tiles}")


def main():
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    folders = ("h3-fl2va-sequence-release", "h3-historical-qkv-blas", "h3-sequence-graph",
               "h3-resident-graph-native", "h3-graph-setup-schedule", "h3-dit-shard-prefetch",
               "h3-bw-dense-and-loading-dec01")
    sys.path[1:1] = [str(afs / name) for name in folders]
    import run_combined_blocks
    import run_mapped_dit as mapped
    import run_linear_reference as reference

    for module, expected in ((mapped, MAPPED), (run_combined_blocks, COMBINED), (reference, REFERENCE)):
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected release source for {module.__name__}")
    reference.run_reference(__file__, mapped, "_h3_staged_upload.py",
                            partial(mapped.install, enabled=True, case="historical"), coverage,
                            case_installers={"pod": partial(mapped.install, enabled=True, case="pod")})


if __name__ == "__main__":
    main()
