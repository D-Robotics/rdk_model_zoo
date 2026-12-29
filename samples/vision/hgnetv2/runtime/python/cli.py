"""Select HGNetV2 models, parse CLI options, and present results."""

# Copyright (c) 2026 D-Robotics Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from utils.py_utils import cls_binding
from utils.py_utils.cls_binding import (  # noqa: F401 - re-exported surface
    OUTPUT_TRANSFORMS,
    AssetRecord,
    BindingError,
    ClassificationContract,
    KNOWN_OUTPUT_SEMANTICS,
    ManifestAssetError,
    ModelBinding,
    ModelSelection,
    RuntimeMetadata,
    SCORE_POLICIES,
    SUPPORTED_TARGETS as _SHARED_TARGETS,
    SampleBindingTable,
    UnsupportedAssetError,
    VariantFacts,
    contract_input_is_packed,
    normalise_score_vector,
    score_vector_shape,
)
from utils.py_utils.cls_binding import MetadataMismatchError  # noqa: F401
from utils.py_utils.platform_profile import (
    PlatformProfile,
    UnsupportedProfileError,
    classification_profiles,
    resolve_profile,
)


#: Targets the shared classification machinery can address.
SUPPORTED_TARGETS = _SHARED_TARGETS
#: Published variants; filenames preserve release case.
SUPPORTED_VARIANTS = ('b0', 'b1', 'b2', 'b3', 'b4')
_SAMPLE_DIR = Path(__file__).resolve().parents[2]
# Identity profiles do not create assets for the unpublished S targets.
PLATFORMS = classification_profiles(url_prefix_s="rdk_s100/HGNetV2")
BINDING_TABLE = SampleBindingTable(
    sample_dir=_SAMPLE_DIR,
    manifest_rows=(("x5", "hgnetv2"),),
    filename_variants={
        'hgnetv2_b0_224x224_nv12.bin': 'b0',
        'hgnetv2_b1_224x224_nv12.bin': 'b1',
        'hgnetv2_b2_224x224_nv12.bin': 'b2',
        'hgnetv2_b3_224x224_nv12.bin': 'b3',
        'hgnetv2_b4_224x224_nv12.bin': 'b4',
    },
    default_variant='b0',
    facts={(v,"x5"): VariantFacts(
        input_height=224, input_width=224,
        output_semantics="source_declared_logits", output_score_policy="softmax",
        resize_type=1, resize_interpolation="linear", letterbox_interpolation="linear",
    ) for v in SUPPORTED_VARIANTS},
)





# BEGIN CONVERTED ARTIFACT BINDINGS
from dataclasses import replace as _with_converted_bindings
CONVERTED_VARIANTS = ('timm-b0-ssld-stage2-ft-in1k', 'timm-b1-ssld-stage2-ft-in1k', 'timm-b2-ssld-stage2-ft-in1k', 'timm-b3-ssld-stage2-ft-in1k', 'timm-b4-ssld-stage2-ft-in1k')
SUPPORTED_VARIANTS = SUPPORTED_VARIANTS + CONVERTED_VARIANTS
BINDING_TABLE = _with_converted_bindings(
    BINDING_TABLE,
    filename_variants={**BINDING_TABLE.filename_variants, **{'hgnetv2_b0_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin': 'timm-b0-ssld-stage2-ft-in1k', 'hgnetv2_b1_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin': 'timm-b1-ssld-stage2-ft-in1k', 'hgnetv2_b2_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin': 'timm-b2-ssld-stage2-ft-in1k', 'hgnetv2_b3_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin': 'timm-b3-ssld-stage2-ft-in1k', 'hgnetv2_b4_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin': 'timm-b4-ssld-stage2-ft-in1k'}},
    facts={**BINDING_TABLE.facts,
        ('timm-b0-ssld-stage2-ft-in1k', 'x5'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b1-ssld-stage2-ft-in1k', 'x5'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b2-ssld-stage2-ft-in1k', 'x5'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b3-ssld-stage2-ft-in1k', 'x5'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b4-ssld-stage2-ft-in1k', 'x5'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
    },
)
# END CONVERTED ARTIFACT BINDINGS

# BEGIN S CONVERTED ARTIFACT BINDINGS 20261103
from dataclasses import replace as _with_s_converted_bindings
SUPPORTED_VARIANTS = tuple(dict.fromkeys((*SUPPORTED_VARIANTS, *('timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103', 'timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103', 'timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103', 'timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103', 'timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103'))))
BINDING_TABLE = _with_s_converted_bindings(
    BINDING_TABLE,
    manifest_rows=tuple(dict.fromkeys((*BINDING_TABLE.manifest_rows, ('s', 'hgnetv2')))),
    s_filename_targets=('s100', 's100p', 's600'),
    filename_variants={**BINDING_TABLE.filename_variants, **{'s100/hgnetv2_b0_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100p/hgnetv2_b0_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's600/hgnetv2_b0_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100/hgnetv2_b1_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100p/hgnetv2_b1_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's600/hgnetv2_b1_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100/hgnetv2_b2_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100p/hgnetv2_b2_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's600/hgnetv2_b2_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100/hgnetv2_b3_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100p/hgnetv2_b3_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's600/hgnetv2_b3_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100/hgnetv2_b4_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100p/hgnetv2_b4_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's600/hgnetv2_b4_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm': 'timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103'}},
    facts={**BINDING_TABLE.facts,
        ('timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100p'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's600'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100p'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's600'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100p'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's600'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100p'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's600'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's100p'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
        ('timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103', 's600'): VariantFacts(input_height=224, input_width=224, resize_type=2, resize_shorter=256, output_semantics='source_declared_logits', output_score_policy='softmax'),
    },
)
# END S CONVERTED ARTIFACT BINDINGS 20261103

def list_available_assets(target: Optional[str] = None) -> tuple[AssetRecord, ...]:
    """Return the finite sample assets read from the existing manifests.

    ``target=None`` or ``target="auto"`` is intentionally host-independent so
    the listing command can run on a workstation.  Every S target (S100,
    S100P, S600) returns no rows: no HGNetV2 asset for those targets
    is present in the source manifest.
    """

    return cls_binding.list_assets(BINDING_TABLE, target)


def resolve_selection(
    target: str = "auto",
    *,
    asset_id: Optional[str] = None,
    variant: Optional[str] = None,
    model_path: Optional[str | Path] = None,
    soc_name: Optional[str] = None,
    board_type: Optional[str] = None,
) -> ModelSelection:
    """Resolve one published HGNetV2 asset and its source-proven contract.

    ``model_path`` is accepted only with an exact qualified manifest reference.
    """

    return cls_binding.resolve_selection(
        BINDING_TABLE,
        target,
        asset_id=asset_id,
        variant=variant,
        model_path=model_path,
        soc_name=soc_name,
        board_type=board_type,
    )


def bind_model(
    selection: ModelSelection, metadata: RuntimeMetadata | Mapping[str, Any]
) -> ModelBinding:
    """Validate actual runtime metadata against the HGNetV2 contract table."""

    return cls_binding.bind_model(BINDING_TABLE, selection, metadata)




# Copyright (c) 2026 D-Robotics Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import argparse
from pathlib import Path
from utils.py_utils.image import read_bgr_image
import sys

from utils.py_utils.labels import load_labels as _load_labels

_ROOT = Path(__file__).resolve().parents[5]
_SAMPLE_DIR = _ROOT / "samples" / "vision" / "hgnetv2"
_DEFAULT_IMAGE = _SAMPLE_DIR / "test_data" / "sandbar.JPEG"
# datasets/ at the repository root holds the dataset assets (class-name
# lists, sample images) shared by all samples.
_DEFAULT_LABELS = _ROOT / "datasets" / "imagenet" / "imagenet_classes.names"


def build_parser() -> argparse.ArgumentParser:
    """Build the SDK-free command line parser for the sample entrypoint."""

    parser = argparse.ArgumentParser(
        description="HGNetV2 ImageNet classification on an observed RDK target."
    )
    parser.add_argument(
        "--target",
        choices=("auto",) + SUPPORTED_TARGETS,
        default="auto",
        help="Execution target (auto, x5, s100, s100p, or s600).",
    )
    parser.add_argument(
        "--asset-id",
        help="Exact manifest reference group:sample:filename; see --list-models.",
    )
    parser.add_argument(
        "--variant",
        choices=SUPPORTED_VARIANTS,
        default=None,
        help="Model variant (default: b0; see --list-models for the "
        "published variant/target combinations).",
    )
    parser.add_argument(
        "--model-path",
        help="Path to an existing compiled artifact; no download is performed.",
    )
    parser.add_argument(
        "--test-img",
        default=str(_DEFAULT_IMAGE),
        help="BGR input image path (default: bundled sandbar.JPEG test image).",
    )
    parser.add_argument(
        "--label-file",
        default=str(_DEFAULT_LABELS),
        help="One-label-per-line ImageNet labels file.",
    )
    parser.add_argument(
        "--top-k",
        "--topk",
        dest="top_k",
        type=int,
        default=5,
        help="Number of results to print (default: 5).",
    )
    parser.add_argument(
        "--resize-type",
        type=int,
        choices=(0, 1, 2),
        default=None,
        help="0 direct resize or 1 letterbox; default follows the bound source.",
    )
    parser.add_argument(
        "--priority",
        type=int,
        default=0,
        help="Runtime scheduling priority (0-255; default: 0).",
    )
    parser.add_argument(
        "--bpu-cores",
        nargs="+",
        type=int,
        default=[0],
        help="Runtime BPU core indexes (default: 0).",
    )
    parser.add_argument(
        "--img-save-path",
        help="Optional path for a simple annotated result image.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--list-models",
        action="store_true",
        help="List manifest-backed sample asset references without board access.",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve/check a selection without loading a model or SDK.",
    )
    return parser


def run_list_models(target: str) -> int:
    """Print the manifest-backed references for ``target`` (model-free)."""

    try:
        records = list_available_assets(target)
    except BindingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("Manifest-backed HGNetV2 asset references:")
    if not records:
        print(f"  no published asset for target: {target}")
        return 0
    for record in records:
        _print_record(record)
    print("Asset IDs above are qualified manifest references, not standalone catalog IDs.")
    return 0


def run_dry_run(args: argparse.Namespace) -> int:
    """Print a concrete contract without detecting hardware or loading SDK."""

    try:
        if args.target == "auto":
            candidates = list_available_assets("auto")
            if args.asset_id is not None:
                candidates = tuple(
                    record for record in candidates if record.asset_id == args.asset_id
                )
            variant = getattr(args, "variant", None)
            if variant is not None:
                candidates = tuple(
                    record for record in candidates if record.variant == variant
                )
            if len(candidates) != 1:
                print("Dry-run needs an explicit target or one qualified asset reference.")
                print("Candidates:")
                for record in candidates:
                    _print_record(record)
                print("No model is downloaded and no SDK is loaded.")
                return 0 if candidates else 2
            record = candidates[0]
            selection = resolve_selection(
                record.target,
                asset_id=record.asset_id,
                model_path=args.model_path,
            )
        else:
            selection = resolve_selection(
                args.target,
                asset_id=args.asset_id,
                variant=getattr(args, "variant", None),
                model_path=args.model_path,
            )
    except BindingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print("Dry-run selection:")
    print(f"  target: {selection.target}")
    print(f"  asset_id: {selection.asset_id}")
    print(f"  sample_id: {selection.sample_id}")
    print(f"  variant: {selection.variant}")
    print(f"  model_path: {selection.model_path}")
    print(f"  model_format: {selection.contract.model_format}")
    print(f"  input_protocol: {selection.contract.input_protocol}")
    print(
        "  input_geometry: "
        f"{selection.contract.input_width}x{selection.contract.input_height}"
    )
    print(f"  output_transform: {selection.contract.output_transform}")
    print(f"  output_rank_rule: squeeze -> ({selection.contract.class_count},)")
    print(f"  output_semantics: {selection.contract.output_semantics}")
    print(f"  output_score_policy: {selection.contract.output_score_policy}")
    print(f"  source_manifest: {selection.contract.source_manifest}")
    print(f"  model_path_exists: {selection.model_path.is_file()}")
    print("No model is downloaded and no SDK is loaded.")
    return 0


def default_labels(label_file: str):
    """Load the labels named by ``--label-file``.

    The parser default points at the bundled label source that matches the
    published class count; an explicit file always wins, and its coverage
    of the bound class count is checked when the classifier is constructed,
    so a mismatched file fails with a concrete error instead of
    mislabeling results.
    """

    return _load_labels(Path(label_file).expanduser())




def print_classification_result(result, selection: ModelSelection, *,
                                top_k: int) -> None:
    """Print the Top-K lines for one finished prediction."""

    print(f"Top-{top_k} results ({selection.target}, {selection.asset_id}):")
    for rank, (class_id, score, label) in enumerate(
        zip(result.class_ids.tolist(), result.scores.tolist(), result.labels), start=1
    ):
        print(f"  Rank {rank}: class={class_id}, label={label}, score={score:.6f}")


def save_result_image(path: Path, image, result) -> None:
    """Write a simple annotated copy of the input image (presentation only)."""

    import cv2

    canvas = image.copy()
    y = 28
    for rank, (class_id, score, label) in enumerate(
        zip(result.class_ids, result.scores, result.labels), start=1
    ):
        cv2.putText(
            canvas,
            f"{rank}: {int(class_id)} {label} {float(score):.4f}",
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
        y += 22
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"failed to save result image: {path}")


def _print_record(record: AssetRecord) -> None:
    print(f"  asset_id: {record.asset_id}")
    print(f"    target: {record.target}")
    print(f"    sample_id: {record.sample_id}")
    print(f"    variant: {record.variant}")
    print(f"    filename: {record.filename}")
    print(f"    format: {record.model_format}")
    print(f"    source_manifest: {record.source_manifest}")


__all__ = [
    "build_parser",
    "default_labels",
    "print_classification_result",
    "read_bgr_image",
    "run_dry_run",
    "run_list_models",
    "save_result_image",
]
