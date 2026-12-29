"""SDK-free S100 model profiles, stage selection and frontend file identities."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from utils.py_utils.assets import Asset, list_assets

SAMPLE_DIR = Path(__file__).resolve().parents[2]

STAGES = ("encoder", "predictor", "decoder")

FILENAMES = {
    "encoder": "s100/paraformer_large_encoder_400x560_s100.hbm",
    "predictor": "s100/paraformer_large_predictor_400x512_s100.hbm",
    "decoder": "s100/paraformer_large_decoder_400x512_s100.hbm",
}

CONTEXT = "/encoder/after_norm/Add_1_output_0"

LOCAL_DIGESTS = {
    "am.mvn": "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5",
    "paraformer_config.yaml": "1d9057edeaba9e131cb98f26011606497cf3af187d8943525ddb5ee36c836b1b",
}

VOCABULARY_DIGEST = "2b20c2b12572d682afff84ce1c8d560f67b8b32a4c1f21567411d141ed352127"


@dataclass(frozen=True)
class Selection:
    """One published stage and its default or explicitly supplied HBM path."""

    target: str
    stage: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool = False


def _asset_ids(filenames):
    return {stage: f"s:paraformer:{name}" for stage, name in filenames.items()}


def resolve_selections(target="auto", *, model_paths=None, asset_ids=None, variant=None):
    """Resolve the complete model group in execution order.

    Args:
        target: Board name or "auto" for local hardware detection.
        model_paths: Optional stage-to-path mapping for all three HBMs.
        asset_ids: Matching stage references, required for external paths.
        variant: Converted profile name, or None for selection by IDs or defaults.

    Returns:
        A tuple of encoder, predictor and decoder selections.

    Raises:
        ValueError: The board, asset group or converted profile is invalid.
    """
    if target == "auto":
        from utils.py_utils.platforms import detect_target

        target = detect_target()
    if target != "s100":
        raise ValueError("Paraformer has a published three-model set only for s100")
    for name, values in (("model_paths", model_paths), ("asset_ids", asset_ids)):
        if values is not None and (
            not isinstance(values, Mapping) or set(values) != set(STAGES)
        ):
            raise ValueError(f"{name} requires exactly encoder, predictor and decoder")
    if model_paths is not None and asset_ids is None:
        raise ValueError("External model paths require explicit matching asset IDs")
    # All three stages must come from the same compilation profile.
    profiles = converted_profiles(target)
    filenames = FILENAMES
    if variant is not None:
        if variant not in profiles:
            raise ValueError("Unknown converted Paraformer target/variant")
        filenames = profiles[variant]["stages"]
    elif asset_ids is not None and asset_ids != _asset_ids(FILENAMES):
        matches = [
            entry["stages"]
            for entry in profiles.values()
            if asset_ids == _asset_ids(entry["stages"])
        ]
        if len(matches) != 1:
            raise ValueError("Select one complete Paraformer three-stage profile")
        filenames = matches[0]

    # Resolve paths only after matching each filename to a published asset.
    assets = {asset.filename: asset for asset in list_assets("s", "paraformer")}
    selected = []
    for stage in STAGES:
        asset = assets.get(filenames[stage])
        if asset is None or asset.format != "hbm" or not asset.url:
            raise ValueError(f"Missing published {stage} HBM asset")
        if asset_ids is not None and asset_ids[stage] != asset.reference:
            raise ValueError(f"Expected {stage} asset-id {asset.reference}")
        path = (
            Path(model_paths[stage]).expanduser()
            if model_paths is not None
            else SAMPLE_DIR / "model" / asset.filename
        )
        selected.append(Selection(target, stage, asset, path, model_paths is not None))
    return tuple(selected)


def converted_profiles(target):
    """Return the board-specific stage groups in the optional O1 registry."""
    # The default HBMs are listed directly in the S-series manifest.
    path = SAMPLE_DIR / "model/converted_assets.json"
    if not path.exists():
        return {}
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("sample") != "paraformer":
        raise ValueError("Invalid Paraformer converted registry")
    return {
        variant: targets[target]
        for variant, targets in document["profiles"].items()
        if target in targets
    }


def variant_for_asset(target, stage, reference):
    """Return the unique profile name or None for a default stage asset."""
    if stage not in STAGES:
        raise ValueError("Unknown Paraformer stage")
    if reference == _asset_ids(FILENAMES)[stage]:
        return None
    matches = [
        variant
        for variant, entry in converted_profiles(target).items()
        if reference == _asset_ids(entry["stages"]).get(stage)
    ]
    if len(matches) != 1:
        raise ValueError("Unknown converted Paraformer stage publication")
    return matches[0]
