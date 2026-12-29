# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Shared ASR artifact identities and vocabulary checks for host and board."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from utils.py_utils.assets import Asset, list_assets

SAMPLE_DIR = Path(__file__).resolve().parents[2]
TARGETS = ("s100", "s600")


@dataclass(frozen=True)
class Selection:
    """A target and its published unmasked model.

    Attributes:
        target: Resolved S100 or S600 board name.
        asset: Matching row from the S-series manifest.
        model_path: Sample-relative default resolved to an absolute path, or override.
        explicit_model_path: Whether the caller supplied the model path.
    """

    target: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool = False


def list_available_assets(target="auto"):
    """List unmasked ASR assets without importing a board runtime."""
    if target not in ("auto", "s100", "s100p", "s600", "x5"):
        raise ValueError(f"Unknown target {target!r}")
    # The masked XLSR53 variant takes two inputs and has a separate entry point.
    filenames = {f"{target_name}/asr.hbm" for target_name in TARGETS}
    assets = tuple(a for a in list_assets("s", "asr") if a.filename in filenames)
    if {a.reference for a in assets} != {f"s:asr:{t}/asr.hbm" for t in TARGETS}:
        raise ValueError("Expected exact S100/S600 ASR publications")
    return tuple(
        a for a in assets if target == "auto" or a.filename.startswith(target + "/")
    )


def resolve_selection(target="auto", *, asset_id=None, model_path=None):
    """Resolve the exact board publication before accepting a path override."""
    if target == "auto":
        from utils.py_utils.platforms import detect_target

        target = detect_target()
    if target not in TARGETS:
        raise ValueError("ASR is published only for s100 and s600")
    asset = list_available_assets(target)[0]
    if asset_id is not None and asset_id != asset.reference:
        raise ValueError(f"Expected asset-id {asset.reference}")
    if model_path is not None and asset_id is None:
        raise ValueError("An external model path requires the exact --asset-id")
    return Selection(
        target,
        asset,
        (
            Path(model_path).expanduser()
            if model_path
            else SAMPLE_DIR / "model" / asset.filename
        ),
        model_path is not None,
    )


# Both frontends decode against the same byte-pinned token order.
VOCABULARY_SIZE = 3503
SHA256 = "33fea3444869c2cd2433f59da079b04ce91515f946d21fe1b0ff3825398bcec7"


def validate_vocabulary(vocabulary):
    """Return unique tokens in ID order with the blank at index zero."""
    if (
        not isinstance(vocabulary, (list, tuple))
        or not vocabulary
        or any(not isinstance(token, str) or not token for token in vocabulary)
        or vocabulary[0] != "<pad>"
        or len(set(vocabulary)) != len(vocabulary)
    ):
        raise ValueError("Expected unique nonempty ordered tokens with <pad> at ID 0")
    return tuple(vocabulary)


def load_vocabulary(path):
    """Verify the published file digest and reconstruct its dense ID mapping."""
    raw = Path(path).expanduser().read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Vocabulary bytes differ from the published ASR token mapping")
    mapping = json.loads(raw)
    if (
        not isinstance(mapping, dict)
        or len(mapping) != VOCABULARY_SIZE
        or any(type(i) is not int for i in mapping.values())
        or set(mapping.values()) != set(range(VOCABULARY_SIZE))
    ):
        raise ValueError("Vocabulary IDs must be unique and contiguous from 0 to 3502")
    # JSON object order need not match the logit column order.
    tokens = [""] * VOCABULARY_SIZE
    for token, i in mapping.items():
        tokens[i] = token
    return validate_vocabulary(tokens)
