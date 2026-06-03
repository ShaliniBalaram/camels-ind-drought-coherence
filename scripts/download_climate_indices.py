#!/usr/bin/env python3
"""Download official ONI and DMI climate-index files for CAMELS conditioning."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "climate_indices"

SOURCES = {
    "oni_cpc": {
        "url": "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt",
        "path": RAW / "oni_cpc_oni_ascii.txt",
    },
    "dmi_psl": {
        "url": "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data",
        "path": RAW / "dmi_psl_hadisst_long.data",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "CAMELS-IND-drought-propagation/0.2"})
    with urllib.request.urlopen(request, timeout=120) as response:
        path.write_bytes(response.read())
    print(f"downloaded {path} bytes={path.stat().st_size} sha256={sha256(path)}")


def main() -> int:
    for source in SOURCES.values():
        download(source["url"], source["path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
