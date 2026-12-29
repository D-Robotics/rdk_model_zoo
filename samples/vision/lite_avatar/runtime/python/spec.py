# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Resolve LiteAvatar stage assets and digests without loading a board SDK."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from utils.py_utils.assets import Asset, list_assets

SAMPLE_DIR = Path(__file__).resolve().parents[2]

STAGES = ("audio_encoder", "audio2mouth", "facegen_encoder", "facegen_decoder")

#: Targets with a published four-model set.  Every target selects all four
#: stages from its own directory — stages are never mixed across targets.
PUBLISHED_TARGETS = ("s100", "s100p", "s600")

FILENAMES = {
    "s100": {
        "audio_encoder": "s100/lite_avatar_encoder_400x560_s100.hbm",
        "audio2mouth": "s100/lite_avatar_audio2mouth_30x50x512_s100.hbm",
        "facegen_encoder": "s100/lite_avatar_net_encode_384x384_s100.hbm",
        "facegen_decoder": "s100/lite_avatar_net_decode_inorm_fullrange_384x384_s100.hbm",
    },
    "s100p": {
        "audio_encoder": "s100p/lite_avatar_encoder_400x560_s100p.hbm",
        "audio2mouth": "s100p/lite_avatar_audio2mouth_30x50x512_s100p.hbm",
        "facegen_encoder": "s100p/lite_avatar_net_encode_384x384_s100p.hbm",
        "facegen_decoder": "s100p/lite_avatar_net_decode_inorm_fullrange_384x384_s100p.hbm",
    },
    "s600": {
        "audio_encoder": "s600/lite_avatar_encoder_400x560_s600.hbm",
        "audio2mouth": "s600/lite_avatar_audio2mouth_30x50x512_s600.hbm",
        "facegen_encoder": "s600/lite_avatar_net_encode_384x384_s600.hbm",
        "facegen_decoder": "s600/lite_avatar_net_decode_inorm_fullrange_384x384_s600.hbm",
    },
}

#: Every published filename across targets (rebuild-manifest entries are
#: validated against this union; the per-target subset is checked at
#: selection time so a manifest cannot mix stages across targets).
ALL_FILENAMES = frozenset(
    filename for target_files in FILENAMES.values() for filename in target_files.values()
)

#: Committed CMVN file pinned by digest (same bytes as the Paraformer sample).
LOCAL_DIGESTS = {
    "am.mvn": "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5",
}


@dataclass(frozen=True)
class Selection:
    """One stage's manifest asset, local path and expected digest source.

    Attributes:
        target: Board target shared by all four stages.
        stage: Model role in pipeline order.
        asset: Published identity with the digest to verify.
        model_path: Local HBM path for this asset.
        explicit_model_path: Whether the caller supplied a model directory.
        digest_source: ``manifest`` for published weights or ``local`` for a rebuild.
    """

    target: str
    stage: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool = False
    digest_source: str = "manifest"


def _validated_digest(filename, digest) -> str:
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(char not in "0123456789abcdefABCDEF" for char in digest)
    ):
        raise ValueError(f"Local rebuild digest for {filename} is not SHA-256")
    return digest.lower()


def load_local_hash_manifest(path) -> dict[str, str]:
    """Read a user-provided ``{filename: sha256}`` rebuild manifest.

    Explicitly identified local rebuilds are accepted through this manifest:
    each listed file is verified against the recorded digest, and the SDK
    shape/target binding still validates the artifact structure.  Filenames
    must come from the published set (a partial list is fine; files that are
    not listed keep their published digests); unknown entries are rejected.
    """

    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, dict) or not records:
        raise ValueError("Local hash manifest must be a nonempty JSON object")
    known = sorted(ALL_FILENAMES)
    hashes = {}
    for filename, digest in records.items():
        if filename not in known:
            raise ValueError(
                f"Local hash manifest names unknown asset {filename!r}; "
                f"expected entries from {known}"
            )
        hashes[filename] = _validated_digest(filename, digest)
    return hashes


def resolve_selections(
    target="auto",
    *,
    model_dir=None,
    local_hashes=None,
):
    """Select the four published models for one target.

    Args:
        target: ``auto`` (hardware detection) or an explicit board target
            (one of :data:`PUBLISHED_TARGETS`).
        model_dir: Optional directory holding the manifest-relative paths
            (default: the sample's ``model/`` directory).
        local_hashes: Optional ``{filename: sha256}`` mapping from
            :func:`load_local_hash_manifest` (validated here as well, so
            direct API callers get the same checks).  Entries must all come
            from the selected target's four filenames — a manifest mixing
            stages across targets is rejected.  A partial mapping is
            allowed: every listed filename switches to its recorded digest
            and is marked ``digest_source="local"``; unlisted files keep
            their published digests.

    Returns:
        tuple: Four :class:`Selection` records in stage order.

    Raises:
        ValueError: The target has no published set, or a manifest row is
            missing/unusable.  (Manual availability: no download URLs.)
    """

    if target == "auto":
        from utils.py_utils.platforms import detect_target

        target = detect_target()
        if target is None:
            raise ValueError(
                "No board detected for --target auto; pass an explicit "
                f"--target (one of {', '.join(PUBLISHED_TARGETS)})"
            )
    if target not in FILENAMES:
        raise ValueError(
            "LiteAvatar publishes the four-model set for "
            f"{', '.join(PUBLISHED_TARGETS)}; got {target!r}"
        )
    if local_hashes is not None:
        foreign = set(local_hashes) - set(FILENAMES[target].values())
        if foreign:
            raise ValueError(
                f"Local hashes mix targets for a {target} run: {sorted(foreign)} "
                "do not belong to this target's four-model set"
            )
        for filename, digest in local_hashes.items():
            _validated_digest(filename, digest)
    assets = {asset.filename: asset for asset in list_assets("s", "lite_avatar")}
    root = Path(model_dir).expanduser() if model_dir else SAMPLE_DIR / "model"
    selected = []
    for stage in STAGES:
        asset = assets.get(FILENAMES[target][stage])
        if asset is None or asset.format != "hbm":
            raise ValueError(f"Missing published {stage} HBM asset")
        local_digest = (local_hashes or {}).get(asset.filename)
        if asset.sha256 is None and local_digest is None:
            raise ValueError(
                f"Published {stage} asset has no digest; pass --models-manifest "
                "for an explicitly identified local rebuild"
            )
        if local_digest is not None and local_digest != asset.sha256:
            asset = replace(asset, sha256=local_digest)
        selected.append(
            Selection(
                target,
                stage,
                asset,
                root / asset.filename,
                model_dir is not None,
                "local" if local_digest is not None else "manifest",
            )
        )
    return tuple(selected)


def missing_models(selections) -> tuple[Path, ...]:
    """Return the model files that still need local preparation."""

    return tuple(
        selection.model_path
        for selection in selections
        if not selection.model_path.is_file()
    )
