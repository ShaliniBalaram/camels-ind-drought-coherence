#!/usr/bin/env python3
"""Download official CAMELS-IND source metadata and selected data files.

This active downloader is intentionally CAMELS-IND only. The older mixed
GHSA/GDW downloader is archived under
`archive/non_camels_main_cleanup_2026-06-03/scripts/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


SOURCES = {
    "camels_ind_metadata": {
        "url": "https://zenodo.org/api/records/14999580",
        "path": RAW / "camels_ind" / "zenodo_record_14999580.json",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, path: Path, timeout: int = 180) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "CAMELS-IND-drought-coherence/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        with path.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    print(f"downloaded {path} bytes={path.stat().st_size} sha256={sha256(path)}")


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def list_camels_ind_files() -> None:
    meta_path = SOURCES["camels_ind_metadata"]["path"]
    if not meta_path.exists():
        download(SOURCES["camels_ind_metadata"]["url"], meta_path)
    record = load_json(meta_path)
    files = record.get("files", [])
    print(f"CAMELS-IND files: {len(files)}")
    for item in files:
        key = item.get("key") or item.get("filename")
        size = item.get("size")
        link = item.get("links", {}).get("self") or item.get("links", {}).get("download")
        print(f"{key}\t{size}\t{link}")


def download_camels_ind_file(filename: str) -> None:
    meta_path = SOURCES["camels_ind_metadata"]["path"]
    if not meta_path.exists():
        download(SOURCES["camels_ind_metadata"]["url"], meta_path)
    record = load_json(meta_path)
    matches = [f for f in record.get("files", []) if (f.get("key") or f.get("filename")) == filename]
    if not matches:
        raise SystemExit(f"{filename} was not found in CAMELS-IND metadata")
    file_info = matches[0]
    url = file_info.get("links", {}).get("self") or file_info.get("links", {}).get("download")
    if not url:
        raise SystemExit(f"No download URL found for {filename}")
    out_path = RAW / "camels_ind" / filename
    download(url, out_path, timeout=900)


def download_camels_ind_sufficient() -> None:
    download_camels_ind_file("CAMELS_IND_Catchments_Streamflow_Sufficient.zip")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "metadata",
            "list-camels-ind",
            "download-camels-ind-file",
            "download-camels-ind-sufficient",
        ],
    )
    parser.add_argument("--camels-ind-file", help="Exact CAMELS-IND filename to download")
    args = parser.parse_args(argv)

    if args.action == "metadata":
        for item in SOURCES.values():
            download(item["url"], item["path"])
    elif args.action == "list-camels-ind":
        list_camels_ind_files()
    elif args.action == "download-camels-ind-file":
        if not args.camels_ind_file:
            raise SystemExit("--camels-ind-file is required")
        download_camels_ind_file(args.camels_ind_file)
    elif args.action == "download-camels-ind-sufficient":
        download_camels_ind_sufficient()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
