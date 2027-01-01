"""Small, fixed research sample. No network activity at import or dashboard startup."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import sleep
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from src.config import ROOT
from src.data.highway import NGSIM_FIELDS
from src.data.i24 import i24, page_records

RAW = ROOT / "data/raw"
MANIFEST = ROOT / "configs/highway_sample.json"
NGSIM = "https://data.transportation.gov/resource/8ect-6jqj.csv"
I24 = "https://datasets-server.huggingface.co/rows"
SPLITS = {
    "train": ["i-80_1113433134900", "i-80_1113436766900"],
    "validation": ["i-80_1113437564900"],
    "US-101": ["us-101_1118846978900", "us-101_1118847842000", "us-101_1118848757000"],
}
OFFSETS = range(0, 2500, 100)
I24_START = 1669032000


def urls():
    for split in SPLITS.values():
        for name in split:
            site, epoch = name.split("_")
            lo = int(epoch) + 180_000
            query = {
                "$select": NGSIM_FIELDS,
                "$where": f"location='{site}' and global_time >= {lo} and global_time < {lo + 60000} "
                "and frame_id >= 1800 and frame_id < 2400 and frame_id % 2 = 0",
                "$order": "frame_id,vehicle_id",
                "$limit": 130001,
            }
            yield f"ngsim/{name}.csv", NGSIM + "?" + urlencode(query)
    for offset in OFFSETS:
        query = {
            "dataset": "fatlonder/i24",
            "config": "default",
            "split": "train",
            "offset": offset,
            "length": 100,
        }
        yield f"i24/{offset}.json", I24 + "?" + urlencode(query)


def digest(name, raw):
    if name.startswith("i24/"):
        # Ignore viewer metadata, but bind every row, its index and completeness.
        rows = json.loads(raw)["rows"]
        if len(rows) != 100 or any(r["truncated_cells"] for r in rows):
            raise ValueError(f"Incomplete page {name}")
        raw = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def fetch(url):
    for delay in (10, 30, 60, None):
        try:
            with urlopen(url, timeout=100) as response:
                return response.read()
        except (URLError, TimeoutError) as exc:
            if delay is None:
                raise
            print(f"{exc}. Retrying in {delay}s.", flush=True)
            sleep(delay)


def verify(raw=RAW, *, download=False, include_i24=True):
    """Reuse verified cache files. Never silently accept a changed data release."""
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))
    used = {}
    for name, url in urls():
        if not include_i24 and name.startswith("i24/"):
            continue
        path = raw / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(
                    f"{path} missing. Run python -m src.data.highway_sample"
                )
            print(f"Downloading {name}", flush=True)
            content = fetch(url)
            if digest(name, content) != expected[name]:
                raise ValueError(f"Upstream data changed: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(content)
            tmp.replace(path)
        used[name] = digest(name, path.read_bytes())
        if used[name] != expected[name]:
            raise ValueError(f"Unexpected data in {path}. Check the file and source version.")
    return used


def i24_sample(raw, hz):
    paths = (raw / "i24" / f"{n}.json" for n in OFFSETS)
    return i24(page_records(paths), I24_START, hz=hz)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--ngsim-only", action="store_true")
    args = parser.parse_args()
    files = verify(args.raw, download=True, include_i24=not args.ngsim_only)
    print(f"Verified {len(files)} files in {args.raw}")
