"""Repack the uncompressed module tree using the original deterministic ZIP metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def build(root, out):
    manifest = json.loads((root/"manifest.json").read_bytes())
    with zipfile.ZipFile(out,"x") as z:
        for name in sorted([*manifest["members"],"manifest.json"]):
            data = (root/name).read_bytes()
            if name != "manifest.json" and hashlib.sha256(data).hexdigest() != manifest["members"][name]:
                raise ValueError("Unexpected module bytes: "+name)
            item = zipfile.ZipInfo(name,(2026,12,1,0,0,0))
            item.create_system=3
            item.external_attr=0o100644 << 16
            z.writestr(item,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    actual = hashlib.sha256(out.read_bytes()).hexdigest()
    if actual != "41155ee769c2088c272b1c2880495174646c7df82fa3a5689b5357089a0d2ace":
        raise RuntimeError(f"Rebuilt runtime checksum: {actual}")
    print(actual,out)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    build(Path(__file__).resolve().parent/"modules",args.output)
