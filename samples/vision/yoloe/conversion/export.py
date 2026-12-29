# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export a local YOLOE PF checkpoint and compare its ten outputs on the CPU."""

import argparse
from tempfile import TemporaryDirectory
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.py_utils.assets import sha256_file
from samples.vision.yoloe.model.vocabulary import LABELS_SHA256

WEIGHTS_SHA256 = {
    "26n": "ae805a9ac11c85214588b32da8248d68a516e1d071465e1e86a03cbfadb66ba7",
    "26s": "01605da3f2e0e5325df45d5f5eef8e40b5b5c7d085399be3c33ac638258b150a",
    "26m": "f37e6c82d9d40763b254aff0f846cb5b3153c4726a2ac0003e9890f996e5ec03",
    "26l": "8b0ff5ecfd5baa0ebed509efb00aacff52faae2f6770e7ffa2a223231b9653c0",
    "26x": "6591e328fc0012a00beba95710d159c26b0e2dd728ee04b0c8eca1fa0ff859f2",
    "11s": "292bdf157a9ec7315f34b567cb93467c5043cd1889a1cc18abbfdeb88d7a948d",
    "11m": "0e31ac208a31b591c20c69f6e525110cc9e96a7dbc1dc2e441ae46597205bbfd",
    "11l": "bf39e17c356f4b73977aa978bbdf6d19d0830e6bff46727d2d1f260414e41e0f",
    "v8l": "0d2fb81eac1f56ed8ac078fb8f4290da8f3a5c13e2c8ca655895a7d6ce08ee37",
    "v8m": "d087e8e0ea53cf56c5329939a3df9246e6ec45cdd41a3fe82ba38dce89b9d538",
    "v8s": "df213f389d69a0df544cc1a3e500f567176468e4b4ed2ce933b8073c27539ac1",
}
VARIANTS = ("v8s", "v8m", "v8l", "11s", "11m", "11l", "26n", "26s", "26m", "26l", "26x")


def _verify_weights(weights, variant, override):
    digest = sha256_file(weights)
    expected = WEIGHTS_SHA256[variant] if override is None else override
    if not isinstance(expected, str) or expected.lower() != digest:
        raise ValueError("Checkpoint does not match the default or explicit --weights-sha256")
    return digest


def export_checkpoint(*, weights, variant, output_dir, test_image=None, threads=2,
                      validation_images=(), validate_random=False, opset=None, weights_sha256=None):
    """Write a fresh export directory; no downloads, compiler, board or target claim."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown PF variant: {variant}")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer.")
    weights = Path(weights).expanduser().resolve()
    root = Path(output_dir).expanduser().absolute()
    if root.is_symlink():
        raise FileExistsError(root)
    root = root.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Local checkpoint required: {weights}")
    if root.exists():
        raise FileExistsError(f"Refusing existing export directory: {root}")
    checkpoint_sha = _verify_weights(weights, variant, weights_sha256)
    if opset is None:
        opset = 17 if variant.startswith("26") else 11
    if opset not in (11, 17):
        raise ValueError("Expected opset 11 or 17")
    import torch
    import onnxruntime as ort
    import numpy as np
    import ultralytics
    from ultralytics import YOLOE
    from ultralytics.nn.modules.head import YOLOESegment, YOLOESegment26
    from samples.vision.yoloe.conversion.export_heads import (
        RawPFModel,
        reference_outputs,
        OUTPUT_NAMES,
    )
    from samples.vision.yoloe.conversion.contract import inspect_graph
    from samples.vision.yoloe.conversion.calibration import calibration_tensor
    from utils.py_utils.yoloe26_geometry import prepare_rgb

    if ultralytics.__version__ != "8.4.127":
        raise ValueError("Use the pinned export environment: ultralytics==8.4.127.")
    destination = root
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        root = Path(temporary) / "stage"
        root.mkdir(parents=True, exist_ok=False)
        report = {
            "status": "exporting",
            "variant": variant,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint": str(weights),
            "checkpoint_sha256": checkpoint_sha,
            "versions": {
                "torch": torch.__version__,
                "ultralytics": ultralytics.__version__,
                "onnxruntime": ort.__version__,
            },
            "validation": {
                "upstream_static_pf": "not-run",
                "onnx_float": "not-run",
                "onnx_graph": "not-run",
                "compiled_model": "not-run",
                "board": "not-run",
                "dataset_accuracy": "not-run",
            },
        }
        original_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(threads)
            network = YOLOE(str(weights)).model.cpu().float().eval()
            if sha256_file(weights) != checkpoint_sha:
                raise ValueError("Checkpoint changed while loading.")
            expected_type = YOLOESegment26 if variant.startswith("26") else YOLOESegment
            if type(network.model[-1]) is not expected_type:
                raise ValueError(f"Checkpoint head does not match variant {variant}.")
            if network.yaml.get("scale") != variant[-1]:
                raise ValueError(
                    f'Checkpoint scale {network.yaml.get("scale")!r} does not match variant {variant}.'
                )
            names = network.names
            if isinstance(names, dict):
                if set(names) != set(range(4585)):
                    raise ValueError("PF class IDs must be contiguous 0..4584.")
                names = [names[i] for i in range(4585)]
            if len(names) != 4585 or any(not isinstance(name, str) for name in names):
                raise ValueError("Expected 4585 checkpoint-ordered PF labels.")
            labels = ("\n".join(names) + "\n").encode("utf-8")
            if sha256(labels).hexdigest() != LABELS_SHA256:
                raise ValueError(
                    "Checkpoint vocabulary differs from the fixed PF vocabulary."
                )
            names_path = root / f"yoloe_{variant}_seg_pf.names"
            names_path.write_bytes(labels)
            wrapper = RawPFModel(network, variant).eval()
            def make_sample(image_path):
                if image_path is None:
                    value = torch.rand(
                        (1, 3, 640, 640), generator=torch.Generator().manual_seed(0)
                    )
                    record = {"kind": "seeded_random", "seed": 0}
                else:
                    import cv2

                    image_path = Path(image_path).expanduser().resolve()
                    image_bytes = image_path.read_bytes()
                    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8),
                                         cv2.IMREAD_COLOR) if image_bytes else None
                    if image is None:
                        raise ValueError(f"Unreadable test image: {image_path}")
                    tensor = prepare_rgb(image) if variant.startswith("26") else (
                        calibration_tensor(image, "x5", variant, local_graph=variant.startswith("v8")) / 255
                    )
                    value = torch.from_numpy(tensor)
                    record = {"kind": "image", "path": str(image_path),
                              "sha256": sha256(image_bytes).hexdigest()}
                record["tensor_sha256"] = sha256(value.numpy().tobytes()).hexdigest()
                return value, record

            image_cases = [test_image, *validation_images]
            if validate_random and test_image is not None:
                image_cases.append(None)
            samples = [make_sample(path) for path in image_cases]
            sample = samples[0][0]
            report["validation_input"] = samples[0][1]
            report["validation_cases"] = [
                {"input": record, "upstream_static_pf": "not-run", "onnx_float": "not-run"}
                for _, record in samples
            ]
            report["planned_validation_cases"] = len(samples)
            onnx_path = root / f"yoloe_{variant}_seg_pf.onnx"
            with torch.inference_mode():
                report["validation"]["upstream_static_pf"] = "running"
                expected, comparison = reference_outputs(wrapper, sample)
                report["validation"]["upstream_comparison"] = comparison
                report["validation_cases"][0].update(
                    upstream_static_pf="passed", upstream_comparison=comparison
                )
                report["validation"]["upstream_static_pf"] = (
                    "passed" if len(samples) == 1 else "partial"
                )
                report["validation"]["onnx_graph"] = "running"
                torch.onnx.export(
                    wrapper,
                    (sample,),
                    str(onnx_path),
                    input_names=["images"],
                    output_names=list(OUTPUT_NAMES),
                    opset_version=opset,
                    dynamo=False,
                    do_constant_folding=True,
                    external_data=False,
                )
            facts = inspect_graph(onnx_path, names_path, variant)
            if facts["opset"] != opset:
                raise ValueError("Exported ONNX opset differs from requested version")
            report["graph"] = facts
            report["validation"]["onnx_graph"] = "passed"
            report["validation"]["onnx_float"] = "running"
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            # Validate the exported graph itself. CPU graph fusions can add numerical
            # drift (observed on E11m); optimized-engine acceptance is a separate task.
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            report["validation"]["onnx_graph_optimization"] = "ORT_DISABLE_ALL"
            session = ort.InferenceSession(
                str(onnx_path), options, providers=["CPUExecutionProvider"]
            )
            errors = {}
            report["validation"]["onnx_max_abs_error"] = errors
            for index, (sample, _) in enumerate(samples):
                case = report["validation_cases"][index]
                if index:
                    case["upstream_static_pf"] = "running"
                    with torch.inference_mode():
                        expected, comparison = reference_outputs(wrapper, sample)
                    case.update(upstream_static_pf="passed", upstream_comparison=comparison)
                case["onnx_float"] = "running"
                actual = session.run(list(OUTPUT_NAMES), {"images": sample.numpy()})
                case_errors = {}
                case["onnx_max_abs_error"] = case_errors
                for name, reference, result in zip(OUTPUT_NAMES, expected, actual, strict=True):
                    reference = reference.numpy()
                    if result.shape != reference.shape or result.dtype != np.float32:
                        raise ValueError(f"ONNX output shape/dtype mismatch: {name}")
                    if not np.isfinite(result).all() or not np.isfinite(reference).all():
                        raise ValueError(f"Non-finite float output: {name}")
                    case_errors[name] = float(np.max(np.abs(result - reference)))
                    errors[name] = max(errors.get(name, 0.0), case_errors[name])
                    np.testing.assert_allclose(
                        result, reference, rtol=2e-3, atol=2e-3, err_msg=name
                    )
                case["onnx_float"] = "passed"
            report["validation"].update(
                upstream_static_pf="passed", onnx_float="passed",
                onnx_max_abs_error=errors, rtol=2e-3, atol=2e-3
            )
            report.update(
                status="float_checked",
                onnx=str(destination / onnx_path.name),
                names=str(destination / names_path.name),
                opset=opset,
            )
        except Exception as error:
            for stage, value in report["validation"].items():
                if value == "running":
                    report["validation"][stage] = "failed"
            for case in report.get("validation_cases", []):
                for stage in ("upstream_static_pf", "onnx_float"):
                    if case[stage] == "running":
                        case[stage] = "failed"
            report.update(status="export_failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            torch.set_num_threads(original_threads)
            report["finished_utc"] = datetime.now(timezone.utc).isoformat()
            (root / "export.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        root.rename(destination)
    return report


def build_parser():
    """Build the export CLI without importing ML frameworks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opset", type=int, choices=(11, 17), default=None,
                        help="11 for X5, 17 for S. Defaults to 17 for E26 and 11 otherwise.")
    parser.add_argument("--weights-sha256", type=str, default=None,
                        help="Override the default PF digest with a trusted custom checkpoint SHA-256.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-image", type=Path)
    parser.add_argument("--validation-image", type=Path, action="append", default=[],
                        help="Additional real image checked against the same exported graph; repeatable.")
    parser.add_argument("--validate-random", action="store_true",
                        help="Also run the native seed-0 random case when test-image is provided.")
    parser.add_argument("--threads", type=int, default=2)
    return parser


def main(argv=None):
    """Export and report a verified checkpoint."""
    args = build_parser().parse_args(argv)
    try:
        result = export_checkpoint(
            weights=args.weights, weights_sha256=args.weights_sha256, opset=args.opset,
            variant=args.variant,
            output_dir=args.output_dir,
            test_image=args.test_image,
            threads=args.threads,
            validation_images=args.validation_image,
            validate_random=args.validate_random,
        )
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, OSError, ImportError, RuntimeError, AssertionError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
