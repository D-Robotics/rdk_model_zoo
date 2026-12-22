# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Download pinned official DStereo artifacts and verify their SHA-256."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional, Sequence

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.py_utils import platforms
from utils.py_utils.assets import Asset, download_asset

HERE = Path(__file__).resolve().parent
VARIANTS_PATH = HERE / "variants.json"
SUPPORTED_TARGETS = ("x5", "s100", "s600")
SUPPORTED_VARIANTS = ("v2.4", "v2.7", "v3.1")
REQUIRED_FIELDS = (
    "target",
    "variant",
    "filename",
    "format",
    "input_format",
    "input_size",
    "output_size",
    "sha256",
    "size_bytes",
    "url",
    "postprocess_type",
)


def load_variants(path: Path = VARIANTS_PATH) -> list[dict]:
    """Load and validate the DStereo variant matrix.

    Args:
        path: Path to ``variants.json``.

    Returns:
        The validated list of variant rows.

    Raises:
        ValueError: If the matrix is malformed or duplicates a pair.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("variants") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("variants.json must contain a non-empty 'variants' array")
    seen: set[tuple[str, str]] = set()
    validated = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"variants.json row {index} must be an object")
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            raise ValueError(
                f"variants.json row {index} is missing {', '.join(missing)}"
            )
        target = str(row["target"]).lower()
        variant = str(row["variant"]).lower()
        if target not in SUPPORTED_TARGETS:
            raise ValueError(
                f"variants.json row {index} has unsupported target {target!r}"
            )
        if variant not in SUPPORTED_VARIANTS:
            raise ValueError(
                f"variants.json row {index} has unsupported variant {variant!r}"
            )
        if (target == "x5") != (variant == "v2.7"):
            raise ValueError(f"Unsupported combination {target} + {variant}")
        if row["postprocess_type"] != (
            "v3_direct" if variant == "v3.1" else "v2_convex"
        ):
            raise ValueError("Invalid postprocess type")
        if not row["url"].startswith("https://") or row["size_bytes"] <= 0:
            raise ValueError("Invalid artifact URL or size")
        key = (target, variant)
        if key in seen:
            raise ValueError(
                f"variants.json duplicates combination {target} + {variant}"
            )
        seen.add(key)
        filename = str(row["filename"])
        if Path(filename).name != filename or "/" in filename or "\\" in filename:
            raise ValueError(
                f"variants.json row {index} has unsafe filename {filename!r}"
            )
        fmt = str(row["format"]).lower()
        if fmt not in ("bin", "hbm") or not filename.endswith("." + fmt):
            raise ValueError(
                f"variants.json row {index} format does not match filename"
            )
        if str(row["input_format"]).lower() != "nv12":
            raise ValueError(f"variants.json row {index} has unknown input_format")
        for field in ("input_size", "output_size"):
            size = row[field]
            if (
                not isinstance(size, list)
                or len(size) != 2
                or any(not isinstance(part, int) or part <= 0 for part in size)
            ):
                raise ValueError(f"variants.json row {index} has invalid {field}")
        digest = row["sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdefABCDEF" for char in digest)
        ):
            raise ValueError(f"variants.json row {index} has invalid sha256")
        validated.append(dict(row, target=target, variant=variant, format=fmt))
    return validated


def _normalize_target(target: str) -> str:
    value = str(target).strip().lower()
    if value == "s100p":
        raise ValueError(
            "Unsupported target 's100p': DStereo supports x5, s100 and s600 only."
        )
    if value not in ("auto", "all") + SUPPORTED_TARGETS:
        raise ValueError(
            f"Unknown target {target!r}; supported targets: "
            "auto, x5, s100, s600, all."
        )
    return value


def _normalize_variant(variant: str) -> str:
    value = str(variant).strip().lower()
    if value not in ("auto", "all") + SUPPORTED_VARIANTS:
        raise ValueError(
            f"Unknown variant {variant!r}; supported variants: auto, v2.4, v2.7, v3.1, all."
        )
    return value


def select_variants(
    target: str = "auto",
    variant: str = "auto",
    *,
    rows: Optional[list[dict]] = None,
    detect: Optional[Callable[[str], str]] = None,
) -> list[dict]:
    """Resolve a target/variant selection against the supported matrix.

    Args:
        target: auto, x5, s100, s600 or all.
        variant: auto, v2.4, v2.7, v3.1 or all.
        rows: Optional preloaded variant rows.
        detect: Optional auto-target resolver for tests.

    Returns:
        Matching matrix rows in manifest order.

    Raises:
        ValueError: For unsupported or unknown targets, variants or pairs.
    """
    rows = load_variants() if rows is None else rows
    wanted_target = _normalize_target(target)
    wanted_variant = _normalize_variant(variant)
    if wanted_target == "auto":
        resolver = detect or platforms.resolve_target
        resolved = str(resolver("auto")).strip().lower()
        if resolved == "s100p":
            raise ValueError(
                "Unsupported target 's100p': DStereo supports x5, s100 and s600 only."
            )
        if resolved not in SUPPORTED_TARGETS:
            raise ValueError(f"Unknown detected target {resolved!r}")
        wanted_target = resolved
    selected = [
        row
        for row in rows
        if (wanted_target == "all" or row["target"] == wanted_target)
        and (
            wanted_variant == "all"
            or row["variant"] == wanted_variant
            or (
                wanted_variant == "auto"
                and row["variant"] == ("v2.7" if row["target"] == "x5" else "v3.1")
            )
        )
    ]
    if not selected:
        raise ValueError(
            f"Unsupported DStereo combination {wanted_target} + {wanted_variant}; "
            "supported pairs are x5+v2.7, s100+v2.4, s100+v3.1, s600+v2.4 "
            "and s600+v3.1."
        )
    return selected


def resolve_manifest_asset(row: dict) -> Asset:
    """Build the shared downloader descriptor from a validated TROS row."""
    group = "x5" if row["target"] == "x5" else "s"
    return Asset(
        group, "dstereo", row["filename"], row["format"], row["url"], row["sha256"]
    )


def download_variant(row: dict, output_dir: Path, *, force: bool = False) -> str:
    """Download and verify one selected artifact, returning its observed digest.

    Args:
        row: One validated row from ``variants.json``.
        output_dir: Destination directory; the manifest filename is used.
        force: Re-download and replace an existing destination after verification.

    Returns:
        Observed SHA-256 hex digest.
    """
    asset = resolve_manifest_asset(row)
    destination = Path(output_dir).expanduser() / row["filename"]

    def check_size(path):
        if path.stat().st_size != row["size_bytes"]:
            raise ValueError(f"Size mismatch for {asset.reference}")

    if destination.exists() and not force:
        digest = download_asset(asset, destination)
        check_size(destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
            staging = Path(folder) / destination.name
            digest = download_asset(asset, staging)
            check_size(staging)
            if force:
                os.replace(staging, destination)
            else:
                os.link(staging, destination)
    print(f"Prepared {asset.reference} at {destination}")
    print(f"Observed SHA-256: {digest}")
    return digest


def format_list(rows: list[dict]) -> list[str]:
    """Format the supported matrix and current manifest status for --list."""
    lines = []
    for row in rows:
        lines.append(
            "\t".join(
                (
                    row["target"],
                    row["variant"],
                    row["filename"],
                    row["format"],
                    row["input_format"],
                    "x".join(str(value) for value in row["input_size"]),
                    "x".join(str(value) for value in row["output_size"]),
                    "downloadable",
                )
            )
        )
    return lines


def list_rows(rows: list[dict], target: str, variant: str) -> list[dict]:
    """Validate explicit list filters and return matching matrix rows.

    ``auto`` and ``all`` select all rows for their respective axis, preserving
    the dependency-free complete listing. Explicit target/variant values are
    validated through the same selection rules used for downloads.
    """
    wanted_target = _normalize_target(target)
    wanted_variant = _normalize_variant(variant)
    if wanted_target == "auto":
        wanted_target = "all"
    if wanted_variant == "auto":
        wanted_variant = "all"
    if wanted_target in SUPPORTED_TARGETS and wanted_variant in SUPPORTED_VARIANTS:
        return select_variants(wanted_target, wanted_variant, rows=rows)
    selected = [
        row
        for row in rows
        if (wanted_target == "all" or row["target"] == wanted_target)
        and (wanted_variant == "all" or row["variant"] == wanted_variant)
    ]
    if not selected:
        raise ValueError(
            f"Unsupported DStereo combination {wanted_target} + {wanted_variant}"
        )
    return selected


def build_parser() -> argparse.ArgumentParser:
    """Build the dependency-free DStereo downloader command line."""
    parser = argparse.ArgumentParser(
        description="Download manifest-backed DStereo model artifacts."
    )
    parser.add_argument(
        "--target",
        type=str,
        default="auto",
        help="Target artifact to prepare: auto, x5, s100, s600 or all (default: auto).",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="auto",
        help="Graph version to prepare: auto, v2.4, v2.7, v3.1 or all (default: auto).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE,
        help="Directory receiving the artifact filename (default: this model directory).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and replace an existing file after SHA-256 verification.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List the complete supported matrix and current manifest status.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the downloader command and return a shell status."""
    args = build_parser().parse_args(argv)
    try:
        rows = load_variants()
        if args.list:
            for line in format_list(list_rows(rows, args.target, args.variant)):
                print(line)
            return 0
        selected = select_variants(args.target, args.variant, rows=rows)
        for row in selected:
            download_variant(row, args.output_dir, force=args.force)
    except (ValueError, OSError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
