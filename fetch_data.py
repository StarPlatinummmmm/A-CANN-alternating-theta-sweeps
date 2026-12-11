"""Download the seven published archives and verify Figshare's sizes and MD5 checksums."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MANIFEST = Path(__file__).with_name("data-sources.json")


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest() == item["md5"]


def fetch(item, base):
    dst = base / item["dataset"] / item["name"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not valid(dst, item):
        with NamedTemporaryFile(dir=dst.parent, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            with urlopen(item["url"], timeout=120) as src, partial.open("wb") as out:
                copyfileobj(src, out, 1024 * 1024)
            if not valid(partial, item):
                raise ValueError(f"Checksum mismatch for {dst.name}")
            partial.replace(dst)
        finally:
            partial.unlink(missing_ok=True)
    print(f"Verified {dst}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["avn", "gardner", "all"])
    p.add_argument("--out", type=Path, default=Path("data"))
    a = p.parse_args()
    for item in json.loads(MANIFEST.read_text()):
        if a.dataset in ("all", item["dataset"]):
            fetch(item, a.out)
