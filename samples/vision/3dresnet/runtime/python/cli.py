# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""R3D-18 CLI options, model previews, and report.

``main.py`` uses these helpers to parse arguments, preview a selection, load
the Kinetics-400 label mapping, and assemble the JSON prediction report. The
classification flow itself lives in ``classification.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Re-export the selection API for applications that import it from the CLI.
from .spec import (
    ASSET_FILENAME,
    ASSET_ID,
    CLASS_COUNT,
    INPUT_SHAPE,
    ModelSelection,
    SAMPLE_DIR,
    SUPPORTED_TARGETS,
    list_available_assets,
    resolve_selection,
)


DEFAULT_CLIP = SAMPLE_DIR / "test_data/video0.npy"
DEFAULT_LABELS = SAMPLE_DIR / "test_data/kinetics_classnames.json"


def build_parser() -> argparse.ArgumentParser:
    """Build the R3D-18 command-line parser with source defaults.

    Returns:
        argparse.ArgumentParser: Parser for selection, input, scheduling,
        and model-free listing/dry-run options.
    """
    parser = argparse.ArgumentParser(description="Run 3D ResNet-18 video action classification.")
    parser.add_argument("--target", choices=("auto", *SUPPORTED_TARGETS), default="auto")
    parser.add_argument("--asset-id", default=None, help="Exact manifest asset reference.")
    parser.add_argument("--model-path", default=None, help="External HBM path; requires --asset-id.")
    parser.add_argument("--test-clip", default=str(DEFAULT_CLIP), help="Preprocessed float32 clip .npy path.")
    parser.add_argument("--label-file", default=str(DEFAULT_LABELS), help="Kinetics-400 JSON mapping path.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of predictions, 1..400.")
    parser.add_argument("--priority", type=int, default=0, help="Runtime priority 0..255.")
    parser.add_argument("--bpu-cores", type=int, nargs="+", default=[0], help="Nonnegative BPU core indexes.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-models", action="store_true", help="List exact manifest assets without loading SDK.")
    mode.add_argument("--dry-run", action="store_true", help="Resolve the contract without loading SDK or files.")
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the stable CLI contract without reading board identity.

    Args:
        argv: Optional command-line argument sequence, excluding the program
            name. None reads sys.argv through argparse.

    Returns:
        argparse.Namespace: Parsed options.
    """
    return build_parser().parse_args(argv)


def run_list_models(target) -> int:
    """Print the exact manifest asset references for ``target`` (model-free).

    Args:
        target: Concrete target or ``auto``.

    Returns:
        int: 0 after printing the list.
    """
    assets = list_available_assets(target)
    for asset in assets:
        print(asset.reference)
    print(f"{len(assets)} exact asset; no model loaded.")
    return 0


def run_dry_run(selection) -> int:
    """Print the resolved selection contract without loading SDK or files.

    Args:
        selection: Resolved selection to preview.

    Returns:
        int: 0 after printing the preview.
    """
    # Tensor names come from the SDK and are unknown during a host preview.
    print(json.dumps({
        "target": selection.target,
        "asset_id": selection.asset.reference,
        "model_path": str(selection.model_path),
        "model_path_exists": selection.model_path.is_file(),
        "input": {"name": "runtime metadata input name", "shape": list(INPUT_SHAPE), "dtype": "float32"},
        "output": {"name": "runtime metadata output name", "shape": [1, CLASS_COUNT], "dtype": "float32", "semantic": "source logits"},
        "source_manifest": selection.asset.source_path,
    }, indent=2, ensure_ascii=False))
    return 0


def load_labels(path: str | Path) -> dict[int, str]:
    """Load and validate the exact published Kinetics-400 class mapping.

    Args:
        path: JSON file mapping class names to integer class ids.

    Returns:
        dict[int, str]: Class id to class name for all 400 classes.

    Raises:
        ValueError: The file is not a 400-entry mapping of unique integer
            ids covering every id from 0 through 399; malformed JSON raises
            ``json.JSONDecodeError``, a ``ValueError`` subclass.
        OSError: The file cannot be read at all.
    """
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        values = json.load(handle)
    if not isinstance(values, dict) or len(values) != 400:
        raise ValueError("Expected a 400-entry Kinetics class-name mapping.")
    # The label file maps names to IDs, but the model returns IDs.
    result: dict[int, str] = {}
    for name, class_id in values.items():
        # Python treats booleans as integers, which could silently alias IDs 0 and 1.
        if isinstance(class_id, bool) or not isinstance(class_id, int):
            raise ValueError(f"Invalid Kinetics class id: {class_id!r}; expected JSON integer.")
        index = class_id
        if index in result or not 0 <= index < 400:
            raise ValueError(f"Kinetics class ids must be unique integers in [0,399], got {index}.")
        result[index] = str(name).replace('"', "")
    if set(result) != set(range(400)):
        raise ValueError("Kinetics class ids must cover every id from 0 through 399.")
    return result


def report(result, labels: dict[int, str], selection, clip_path: Path) -> dict:
    """Assemble the JSON report for one finished prediction.

    Args:
        result: ClassificationResult with ranked class_ids and scores.
        labels: Class-id to name mapping; missing ids render as strings.
        selection: Selection describing the executed artifact.
        clip_path: Executed clip path recorded in the report.

    Returns:
        dict: JSON-serializable report payload.
    """
    return {
        "asset_id": selection.asset.reference,
        "target": selection.target,
        "clip": str(clip_path),
        "predictions": [
            {"class_id": int(class_id), "score": float(score), "label": labels.get(int(class_id), str(int(class_id)))}
            for class_id, score in zip(result.class_ids, result.scores)
        ],
    }
