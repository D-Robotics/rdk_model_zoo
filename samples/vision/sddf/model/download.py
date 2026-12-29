"""Install mixed-precision SDDF models for RDK X5 from the X5 manifest."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import Request, urlopen
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from utils.py_utils.assets import list_assets, sha256_file


def fetch_bin(url, record, target):
    """Download one BIN directly and reject unexpected status or length."""
    request = Request(url, headers={"Accept-Encoding": "identity"})
    with urlopen(request, timeout=60) as source:
        if getattr(source, "status", 200) != 200:
            raise ValueError(f"Unexpected HTTP status {source.status} for {record['bin']}")
        remaining = record["bytes"]
        for chunk in iter(lambda: source.read(256 * 1024), b""):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError("Unexpected BIN length")
            target.write(chunk)
        if remaining:
            raise ValueError("Incomplete model download")


def install(archive, destination, records):
    """Download or extract selected BINs and verify each SHA-256 before installing."""
    assets = {asset.filename: asset for asset in list_assets("x5", "sddf")}
    if archive is not None and not zipfile.is_zipfile(archive):
        raise ValueError(f"Invalid ZIP archive: {archive}")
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
                        asset = assets.get(name)
                        if asset is None or not asset.url:
                            raise ValueError(f"Missing manifest asset URL for {name}")
                        if asset.sha256 and asset.sha256.lower() != record["sha256"].lower():
                            raise ValueError(f"Manifest SHA-256 mismatch for {name}")
                        fetch_bin(asset.url, record, target)
                    else:
                        with zipfile.ZipFile(archive) as bundle:
                            with bundle.open("sddf-rdkx5/models/" + name) as source:
                                shutil.copyfileobj(source, target)
                if temp.stat().st_size != record["bytes"] or sha256_file(temp) != record["sha256"]:
                    raise ValueError(f"Incorrect length or SHA-256: {name}")
                temp.replace(output)
        print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["x5"], default="x5")
    parser.add_argument("--variant", choices=["s", "m", "l", "all"], default="s")
    parser.add_argument("--archive", type=Path, help="Optional local copy of the v0.3.0 ZIP")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    records = json.loads((HERE / "variants.json").read_text(encoding="utf-8"))
    selected = [r for r in records if args.variant in ("all", r["size"])]
    install(args.archive, args.output_dir, selected)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
        sys.exit(str(error))
