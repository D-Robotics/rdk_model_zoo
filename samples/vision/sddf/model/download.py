"""Install mixed-precision SDDF models for RDK X5 from the pinned release."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import Request, urlopen
import zipfile
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from utils.py_utils.assets import list_assets, sha256_file, verify_asset_file


def fetch_member(url, record, target):
    """Fetch only this BIN's raw DEFLATE stream in the v0.3.0 release ZIP."""
    start = record["data_offset"]
    end = start + record["compressed_bytes"] - 1
    request = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    with urlopen(request, timeout=60) as source:
        if source.status != 206 or not source.headers.get("Content-Range", "").startswith(
                f"bytes {start}-{end}/"):
            raise ValueError("Byte ranges unavailable. Download the ZIP and pass --archive PATH.")
        remaining = record["bytes"]
        for chunk in iter(lambda: source.read(256 * 1024), b""):
            data = decoder.decompress(chunk, remaining + 1)
            remaining -= len(data)
            if remaining < 0 or decoder.unused_data:
                raise ValueError("Unexpected ZIP member length")
            target.write(data)
        if remaining or not decoder.eof:
            raise ValueError("Incomplete model download")


def install(archive, destination, records):
    """Verify local archives and check every BIN before installing it."""
    asset, = list_assets("x5", "sddf")
    if archive is not None:
        verify_asset_file(asset, archive)
    destination.mkdir(parents=True, exist_ok=True)
    for record in records:
        name = record["bin"]
        if Path(name).name != name or not name.endswith(".bin"):
            raise ValueError(f"Invalid BIN name: {name}")
        output = destination / name
        if output.exists():
            if sha256_file(output) != record["sha256"]:
                raise ValueError(f"Different model already exists: {output}")
        else:
            with tempfile.TemporaryDirectory(dir=destination) as scratch:
                temp = Path(scratch) / name
                with temp.open("wb") as target:
                    if archive is None:
                        fetch_member(asset.url, record, target)
                    else:
                        with zipfile.ZipFile(archive) as bundle:
                            with bundle.open("sddf-rdkx5/models/" + name) as source:
                                shutil.copyfileobj(source, target)
                if temp.stat().st_size != record["bytes"] or sha256_file(temp) != record["sha256"]:
                    raise ValueError(f"Incorrect length or SHA-256: {name}")
                os.link(temp, output)
        print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["x5"], default="x5")
    parser.add_argument("--variant", choices=["s", "m", "l", "all"], default="s")
    parser.add_argument("--archive", type=Path, help="Local copy of the v0.3.0 ZIP")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    records = json.loads((HERE / "variants.json").read_text(encoding="utf-8"))
    selected = [r for r in records if args.variant in ("all", r["size"])]
    install(args.archive, args.output_dir, selected)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, zipfile.BadZipFile, zlib.error) as error:
        sys.exit(str(error))
