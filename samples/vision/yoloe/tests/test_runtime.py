"""Host selection/metadata/stage checks; fake SDK execution is not board evidence."""

from pathlib import Path
from types import SimpleNamespace
import json
import re
import subprocess
import sys
import unittest
from unittest.mock import patch
import numpy as np

from samples.vision.yoloe.runtime.python.cli import (
    resolve_selection,
    list_models,
)
from samples.vision.yoloe.runtime.python.yoloe import build_runner
from samples.vision.yoloe.runtime.python.yoloe import YOLOE, Config

ROOT = Path(__file__).resolve().parents[4]


def fake_runtime(selection, integer=False):
    names, shapes, data = [], {}, {}
    for stride in (8, 16, 32):
        g = 640 // stride
        for kind, ch in [
            ("cls", 4585),
            ("box", 4 if selection.variant.startswith("26") else 64),
            ("mces", 32),
        ]:
            key = f"{kind}_{stride}"
            names.append(key)
            shapes[key] = (1, g, g, ch)
            data[key] = np.full(shapes[key], -30 if kind == "cls" else 1, np.float32)
    names.append("protos")
    shapes["protos"] = (1, 160, 160, 32)
    data["protos"] = np.ones(shapes["protos"], np.float32)
    data["cls_8"][0, 30, 30, 7] = 6
    data["cls_8"][0, 30, 31, 9] = 5
    ins = (
        {"input": (1, 3, 640, 640)}
        if selection.target == "x5"
        else {"y": (1, 640, 640, 1), "uv": (1, 320, 320, 2)}
    )

    class Runtime:
        model_names = ["m"]
        input_names = {"m": list(ins)}
        input_shapes = ins
        input_dtypes = {n: np.uint8 for n in ins}
        output_names = {"m": list(reversed(names))}
        output_shapes = shapes
        output_dtypes = {n: np.int32 if integer else np.float32 for n in names}
        calls = 0

        def run(self, tensors):
            self.calls += 1
            self.last_input = tensors
            return {"m": data}

    return Runtime(), data


class RuntimeTests(unittest.TestCase):
    def test_x5_int16_catalog(self):
        variants = {v for _, v, _ in list_models("x5") if v.endswith("-int16")}
        self.assertEqual(variants, {f"{f}{s}-int16" for f in ("11", "v8") for s in "sml"})
        for variant in variants:
            selected = resolve_selection("x5", variant=variant)
            self.assertTrue(selected.published_int16)
            self.assertFalse(selected.published_float)
            self.assertEqual(selected, resolve_selection("x5", asset_id=selected.asset.reference))
            with self.assertRaises(ValueError):
                resolve_selection("x5", variant=variant, model_path="custom.bin",
                                  local_float_sha256="a" * 64)
        runtime, _ = fake_runtime(selected)
        loader = lambda: SimpleNamespace(HB_HBMRuntime=lambda p: runtime)
        with self.assertRaisesRegex(ValueError, "requires INT16"):
            build_runner(selected, runtime_loader=loader)
        heads = [n for n in runtime.output_dtypes if n.startswith("cls_")]
        runtime.output_dtypes.update({n: np.int16 for n in heads})
        runtime.output_quants = {n: SimpleNamespace(quant_type="SCALE", scale=[.01],
                                                   zero_point=[]) for n in heads}
        model = YOLOE(selected, runner=build_runner(selected, runtime_loader=loader))
        self.assertTrue(model.local_int16)

    def test_v8_pf_requires_explicit_local_digest(self):
        for target in ("x5", "s100", "s100p", "s600"):
            for variant in ("v8s", "v8m", "v8l"):
                with self.subTest(target=target, variant=variant):
                    with self.assertRaises(ValueError):
                        resolve_selection(target, variant=variant)
                    selection = resolve_selection(target, variant=variant, model_path="pf.bin",
                                                  local_float_sha256="a" * 64)
                    self.assertIsNone(selection.asset)
                    self.assertEqual(selection.variant, variant)


    def test_regular_nv12_matches_full_range_color_boundaries(self):
        from samples.vision.yoloe.runtime.python.yoloe import bgr_to_regular_nv12_planes
        from utils.py_utils.image import bgr_to_nv12_planes

        black = np.zeros((2, 2, 3), np.uint8)
        y, uv = bgr_to_regular_nv12_planes(black)
        np.testing.assert_array_equal(y, 0)
        np.testing.assert_array_equal(uv, 128)
        np.testing.assert_array_equal(bgr_to_nv12_planes(black)[0], 16)
        for value in (127, 255):
            y, uv = bgr_to_regular_nv12_planes(np.full_like(black, value))
            np.testing.assert_array_equal(y, value)
            np.testing.assert_array_equal(uv, 128)
        checker = np.array([[[0, 0, 255], [255, 0, 0]], [[255, 0, 0], [0, 0, 255]]], np.uint8)
        y, uv = bgr_to_regular_nv12_planes(checker)
        np.testing.assert_array_equal(y[0, :, :, 0], [[76, 29], [29, 76]])
        np.testing.assert_array_equal(uv[0, 0, 0], [84, 255])
        red = black.copy()
        red[..., 2] = 255
        y, uv = bgr_to_regular_nv12_planes(red)
        np.testing.assert_array_equal(y, 76)
        np.testing.assert_array_equal(uv, np.array([[[[84, 255]]]], np.uint8))

    def test_converted_x5_exact_identity_and_full_float_binding(self):
        from dataclasses import replace
        from utils.py_utils.assets import Asset
        from samples.vision.yoloe.runtime.python import spec

        name, (variant, digest) = next(iter(spec.CONVERTED_X5.items()))
        asset = Asset("x5", "yoloe", name, "bin", None, digest)
        original = spec.list_assets

        def assets(group, sample):
            rows = tuple(a for a in original(group, sample) if a.filename != name)
            return rows + (asset,) if (group, sample) == ("x5", "yoloe") else rows

        with patch.object(spec, "list_assets", side_effect=assets):
            selected = resolve_selection("x5", variant=variant)
            self.assertEqual(resolve_selection("x5").variant, "11s")
            self.assertEqual(resolve_selection("x5", asset_id=asset.reference), selected)
            self.assertTrue(selected.published_float)
            with self.assertRaises(ValueError):
                resolve_selection("s100", variant=variant)
            runtime, _ = fake_runtime(selected)
            # Actual X5 BIN uses an RGB-shaped NHWC NV12 descriptor.
            runtime.input_names = {"m": ["images"]}
            runtime.input_shapes = {"images": (1, 640, 640, 3)}
            runtime.input_dtypes = {"images": np.uint8}
            runner = build_runner(selected, runtime_loader=lambda: SimpleNamespace(
                HB_HBMRuntime=lambda p: runtime))
            self.assertEqual(len(runner.binding.output_roles), 10)
            integer, _ = fake_runtime(selected, integer=True)
            with self.assertRaises(ValueError):
                build_runner(selected, runtime_loader=lambda: SimpleNamespace(
                    HB_HBMRuntime=lambda p: integer))
            asset = replace(asset, sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                resolve_selection("x5", variant=variant)

    def test_published_matrix_and_defaults(self):
        self.assertEqual(len([r for r in list_models() if re.fullmatch(r'11[sml]|26[nslmx]',r[1])]), 16)
        for target, variant in [("x5", "11s"), ("s100", "11s"), ("s100p", "26n")]:
            selection = resolve_selection(target)
            self.assertEqual(selection.variant, variant)
            self.assertEqual(selection.published_float, target == "x5")
        for variant in ("11m", "11l"):
            selection = resolve_selection("s100", variant=variant)
            self.assertEqual(selection.variant, variant)
            self.assertFalse(selection.published_float)
            self.assertTrue(selection.asset.filename.endswith(".hbm"))
        for target, variant in [
            ("s600", "26n"),
            ("s100p", "11s"),
            ("x5", "26n"),
        ]:
            with self.assertRaises(ValueError):
                resolve_selection(target, variant=variant)

    def test_converted_s_profiles_bind_all_actual_float_heads(self):
        from samples.vision.yoloe.runtime.python.yoloe import RuntimeMetadata,runtime_selection,bind_yoloe_outputs
        path=ROOT/'samples/vision/yoloe/conversion/converted_targets_20261103.json'
        for profile in json.loads(path.read_text())['profiles']:
            with self.subTest(variant=profile['variant'],target=profile['target']['platform']):
                component=profile['components']['model']
                sample='yoloe26_seg'if profile['variant'].startswith('26')else 'yoloe11_seg'
                selected=resolve_selection(profile['target']['platform'],variant=profile['variant'],asset_id='s:'+sample+':'+component['filename'])
                self.assertTrue(selected.published_float)
                self.assertEqual(selected.asset.sha256,component['sha256'])
                values={'model_name':'actual_static_abi'}
                for side in ['input','output']:
                    values[side+'_names']=[v['name']for v in component[side+'s']]
                    values[side+'_shapes']={v['name']:v['shape']for v in component[side+'s']}
                    values[side+'_dtypes']={v['name']:v['dtype']for v in component[side+'s']}
                binding=bind_yoloe_outputs(runtime_selection(selected),RuntimeMetadata(**values),allow_integer=False)
                self.assertEqual(len(binding.output_roles),10)
                self.assertEqual(len(component['precision_outputs']),10)
                for check in ['board_smoke','accuracy','runtime_1','runtime_2','cpp_1','cpp_2']:
                    self.assertEqual(profile['validation'][check],'not-run')

    def test_unpublished_local_pf(self):
        from samples.vision.yoloe.runtime.python.yoloe import runtime_selection
        for target, variant in (("x5", "26n"), ("s100p", "11m"), ("s600", "26x"), ("s600", "11s")):
            kwargs = dict(variant=variant, model_path="local.bin" if target == "x5" else "local.hbm")
            with self.assertRaises(ValueError):
                resolve_selection(target, **kwargs)
            local = resolve_selection(target, **kwargs, local_float_sha256="F" * 64)
            self.assertFalse(local.published_float)
            self.assertIsNone(local.source_asset_id)
            self.assertEqual(runtime_selection(local).target, target)
            with self.assertRaises(ValueError):
                resolve_selection(target, **kwargs, local_float_sha256="a" * 64, asset_id="fake")
        with self.assertRaises(ValueError):
            resolve_selection("s600", variant="11x", model_path="local.hbm", local_float_sha256="a"*64)

    def test_exact_asset_and_custom_float_identity(self):
        s = resolve_selection("x5", variant="11m")
        self.assertEqual(
            resolve_selection("x5", asset_id=s.asset.reference).variant, "11m"
        )
        for kwargs in [
            dict(model_path="other.bin"),
            dict(variant="11s", asset_id=s.asset.reference),
            dict(local_float_sha256="f" * 64),
        ]:
            with self.assertRaises(ValueError):
                resolve_selection("x5", **kwargs)
        custom = resolve_selection(
            "s100", variant="26s", model_path="float.hbm", local_float_sha256="a" * 64
        )
        self.assertTrue(custom.local_float)
        self.assertFalse(custom.published_float)

    def test_published_quantized_route_checks_identity_and_asset_before_sdk(self):
        s = resolve_selection("s100")
        with patch("utils.py_utils.platforms.require_execution_target") as gate:
            with self.assertRaisesRegex(ValueError, "Missing or empty model"):
                build_runner(s)
            gate.assert_called_once_with("s100")

    def test_binding_orders_by_shape_and_rejects_integer(self):
        for target, variant in [("x5", "11s"), ("s100", "26n")]:
            s = resolve_selection(target, variant=variant)
            runtime, data = fake_runtime(s)
            runner = build_runner(
                s,
                runtime_loader=lambda: SimpleNamespace(HB_HBMRuntime=lambda p: runtime),
            )
            self.assertEqual(runner.contract.classes, 4585)
            self.assertEqual(
                runner.binding.output_adapter.role_to_name["cls_8"], "cls_8"
            )
            self.assertEqual(
                runner.contract.nms, "none" if variant.startswith("26") else "classwise"
            )
            runtime.output_dtypes = {n: np.int32 for n in data}
            with self.assertRaises((ValueError, RuntimeError)):
                build_runner(
                    s,
                    runtime_loader=lambda: SimpleNamespace(
                        HB_HBMRuntime=lambda p: runtime
                    ),
                )

    def test_pf26_inverted_candidate_keeps_other_detections(self):
        selection = resolve_selection("s100p", variant="26n")
        runtime, data = fake_runtime(selection)
        data["box_8"][0, 30, 30, 0] = -2
        runner = build_runner(selection, runtime_loader=lambda: SimpleNamespace(HB_HBMRuntime=lambda p: runtime))
        result = YOLOE(selection, runner=runner).predict(np.zeros((320, 640, 3), np.uint8))
        self.assertEqual(result.class_ids.tolist(), [9])
        data["box_8"][0, 30, 30, 0] = -1
        top = YOLOE(selection, Config(max_det=1), runner=runner)
        self.assertFalse(len(top.predict(np.zeros((320, 640, 3), np.uint8)).boxes))
        data["box_8"][0, 30, 30, 0] = 1
        for bottom in (1, 7.5):
            data["box_8"][0, 30, 30:32, 3] = bottom
            self.assertFalse(len(top.predict(np.zeros((32, 640, 3), np.uint8)).boxes))
        self.assertEqual(len(result.masks), 1)

    def test_dfl_ties_and_exact_iou_boundary(self):
        from samples.vision.yoloe.runtime.python.yoloe import _visible_dfl
        from samples.vision.yoloe.runtime.python.geometry import resize_with_transform

        _, transform = resize_with_transform(np.zeros((640, 640, 3), np.uint8), (640, 640), 1)
        boxes = np.array([[0, 0, 3, 2], [0, 0, 3, 2], [1, 0, 4, 2]], np.float32)
        keep, _ = _visible_dfl(boxes, np.ones(3), np.zeros(3), .5, transform, max_det=300)
        np.testing.assert_array_equal(keep, [0, 2])

    def test_dfl_limit_after_nms(self):
        from samples.vision.yoloe.runtime.python.yoloe import _visible_dfl
        from samples.vision.yoloe.runtime.python.geometry import resize_with_transform

        _, transform = resize_with_transform(np.zeros((640, 640, 3), np.uint8), (640, 640), 1)
        boxes = np.tile([1, 2, 3, 4], (301, 1)).astype(np.float32)
        ids = np.arange(301)
        keep, visible = _visible_dfl(boxes, ids / 301, ids, .7, transform, max_det=300)
        np.testing.assert_array_equal(keep, ids[:0:-1])
        self.assertEqual(visible.shape, (300, 4))
        top_two, _ = _visible_dfl(boxes, ids / 301, ids, .7, transform, max_det=2)
        np.testing.assert_array_equal(top_two, [300, 299])

        keep, _ = _visible_dfl(boxes, np.ones(301), np.zeros(301), 1., transform, max_det=300)
        np.testing.assert_array_equal(keep, ids[:300])

    def test_sdk_scale_and_invalid_metadata(self):
        selection = resolve_selection("s100", variant="26n")
        runtime, data = fake_runtime(selection)
        runtime.output_dtypes["box_8"] = np.int32
        data["box_8"] = np.full(data["box_8"].shape, 6, np.int32)
        quant = SimpleNamespace(quant_type="SCALE", scale=[.25], zero_point=[2], axis=3)
        runtime.output_quantization = {"box_8": quant}
        with patch("utils.py_utils.platforms.require_execution_target"), patch(
            "samples.vision.yoloe.runtime.python.yoloe.verify_asset_file"
        ), patch("utils.py_utils.runtime.RuntimeSession") as session:
            session.return_value.runtime = runtime
            runner = build_runner(selection)
            raw = runner.binding.read_raw_outputs({"m": data})
            np.testing.assert_array_equal(runner.binding.read_outputs(raw)["box_8"], 1)
            for scale in ([-1], [np.nan], [1, 2, 3]):
                quant.scale = scale
                with self.assertRaises((ValueError, RuntimeError)):
                    build_runner(selection)

    def test_mock_sessions_and_renamed_heads(self):
        for target in ("x5", "s100", "s100p", "s600"):
            selection = resolve_selection(target, variant="v8s", model_path="local",
                                          local_float_sha256="a" * 64)
            runtime, data = fake_runtime(selection)
            for field in (runtime.output_shapes, runtime.output_dtypes, data):
                field["renamed"] = field.pop("cls_8")
            runtime.output_names["m"] = list(reversed(data))
            for name, value in data.items():
                if value.shape[-1] == 4585:
                    value.fill(-30)
            with patch("utils.py_utils.platforms.require_execution_target"), patch(
                "samples.vision.yoloe.runtime.python.yoloe.sha256_file", return_value="a"*64
            ), patch("utils.py_utils.runtime.RuntimeSession") as session:
                session.return_value.runtime = runtime
                task = YOLOE(selection)
                session.return_value.load.assert_called_once()
                result = task.predict(np.zeros((640, 640, 3), np.uint8))
                self.assertEqual(result.boxes.shape, (0, 4))
                if target == "x5":
                    self.assertEqual(runtime.last_input["m"]["input"].flat[0], 0)
                runtime.model_names = ["m", "other"]
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    YOLOE(selection)

    def test_save_by_default_and_no_save_skips_image_writer(self):
        from samples.vision.yoloe.runtime.python import main
        with patch.object(main, "save_result") as save, patch.object(main, "print_result_report"), patch(
            "samples.vision.yoloe.runtime.python.yoloe.YOLOE"
        ):
            self.assertEqual(main.main(["--target", "x5"]), 0)
            save.assert_called_once()
            self.assertEqual(Path(save.call_args.args[0]), ROOT / "samples/vision/yoloe/outputs/result.jpg")
            save.reset_mock()
            self.assertEqual(main.main(["--target", "x5", "--no-save"]), 0)
        save.assert_not_called()

    def test_three_stages_match_predict_and_own_results(self):
        for target, variant in [("x5", "11s"), ("s100", "11s"), ("s100p", "26n")]:
            s = resolve_selection(target, variant=variant)
            runtime, data = fake_runtime(s)
            runner = build_runner(
                s,
                runtime_loader=lambda: SimpleNamespace(HB_HBMRuntime=lambda p: runtime),
            )
            task = YOLOE(s, runner=runner)
            image = np.zeros((320, 640, 3), np.uint8)
            prepared = task.preprocess(image)
            raw = task.infer(prepared)
            self.assertEqual(runtime.calls, 1)
            actual = task.postprocess(raw, prepared.context)
            result = task.predict(image)
            for name in ("boxes", "scores", "class_ids"):
                np.testing.assert_array_equal(
                    getattr(actual, name), getattr(result, name)
                )
            self.assertEqual(result.mask_layout, "full" if target == "x5" else "roi")
            self.assertEqual(len(result.masks), len(result.boxes))
            self.assertGreater(len(result.boxes), 0)
            snapshots = [mask.copy() for mask in result.masks]
            data["protos"].fill(-1)
            for a, b in zip(result.masks, snapshots):
                np.testing.assert_array_equal(a, b)
            with self.assertRaises(ValueError):
                task.preprocess(image.astype(np.float32))

    def test_protocol_specific_option_validation(self):
        s = resolve_selection("s100", variant="26n")
        runtime, _ = fake_runtime(s)
        runner = build_runner(
            s, runtime_loader=lambda: SimpleNamespace(HB_HBMRuntime=lambda p: runtime)
        )
        for cfg in [
            Config(nms_thres=0.7),
            Config(resize_type=0),
            Config(do_morph=True),
            Config(max_det=True),
            Config(score_thres=1),
        ]:
            with self.assertRaises(ValueError):
                YOLOE(s, cfg, runner=runner)

    def test_cli_host_dry_run_and_matrix(self):
        main = ROOT / "samples/vision/yoloe/runtime/python/main.py"
        for target, variant in [("x5", "11s"), ("s100", "26n"), ("s100p", "26x")]:
            result = subprocess.run(
                [
                    sys.executable,
                    str(main),
                    "--target",
                    target,
                    "--variant",
                    variant,
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            facts = json.loads(result.stdout)
            self.assertEqual(facts["variant"], variant)
            self.assertEqual(facts["published_float"], target == "x5")
        result = subprocess.run(
            [sys.executable, str(main), "--target", "s600", "--variant", "26x", "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)


class BoundaryTests(unittest.TestCase):
    def test_semantic_dictionary_cannot_bypass_tensor_validation(self):
        s = resolve_selection("x5")
        runtime, data = fake_runtime(s)
        runner = build_runner(
            s, runtime_loader=lambda: SimpleNamespace(HB_HBMRuntime=lambda p: runtime)
        )
        task = YOLOE(s, runner=runner)
        context = task.preprocess(np.zeros((320, 640, 3), np.uint8)).context
        for bad in (
            dict(data, unexpected=np.zeros(1)),
            dict(data, protos=data["protos"].astype(np.int32)),
            dict(data, box_8=data["box_8"][:, :, :1]),
        ):
            with self.assertRaises(ValueError):
                task.postprocess(bad, context)

    def test_cli_s11_morph_default_preserves_source(self):
        from samples.vision.yoloe.runtime.python.main import main
        from contextlib import redirect_stdout
        import io

        for target, variant, expected in [
            ("s100", "11s", True),
            ("x5", "11s", False),
            ("s100p", "26n", False),
        ]:
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(
                    main(["--target", target, "--variant", variant, "--dry-run"]), 0
                )
            self.assertEqual(json.loads(out.getvalue())["config"]["do_morph"], expected)

    def test_custom_digest_checked_before_loading(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.hbm"
            path.write_bytes(b"not a real model")
            s = resolve_selection("s100", model_path=path, local_float_sha256="0" * 64)
            with patch("utils.py_utils.platforms.require_execution_target"), patch(
                "utils.py_utils.runtime.RuntimeSession.load"
            ) as load:
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    build_runner(s)
                load.assert_not_called()

    def test_vocabulary_and_visualization(self):
        import tempfile
        import cv2
        from samples.vision.yoloe.runtime.python.cli import (
            load_inputs,
            save_result,
        )
        from samples.vision.yoloe.runtime.python.yoloe import Result

        sample = ROOT / "samples/vision/yoloe"
        image, labels = load_inputs(
            sample / "test_data/office_desk.jpg", sample / "test_data/classes.names"
        )
        self.assertEqual(len(labels), 4585)
        result = Result(
            np.array([[1, 2, 6, 8]], np.float32),
            np.array([0.9], np.float32),
            np.array([7]),
            [np.ones((6, 5), np.uint8)],
            "roi",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.png"
            save_result(path, image, result, labels)
            self.assertEqual(cv2.imread(str(path)).shape, image.shape)
            bad = Path(tmp) / "bad.names"
            bad.write_text("wrong vocabulary")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_inputs(sample / "test_data/office_desk.jpg", bad)


class TransportTests(unittest.TestCase):
    def test_bad_input_rejected_before_sdk_and_raw_arrays_preserved(self):
        for target in ("x5", "s100"):
            s = resolve_selection(target)
            runtime, data = fake_runtime(s)
            runner = build_runner(
                s,
                runtime_loader=lambda: SimpleNamespace(HB_HBMRuntime=lambda p: runtime),
            )
            task = YOLOE(s, runner=runner)
            a = task.preprocess(np.zeros((320, 640, 3), np.uint8))
            b = task.preprocess(np.zeros((640, 320, 3), np.uint8))
            self.assertEqual(a.context.original_size, (320, 640))
            self.assertEqual(b.context.original_size, (640, 320))
            raw = task.infer(a)
            for name in data:
                self.assertIs(raw[name], data[name])
            calls = runtime.calls
            for bad in ({}, {"m": {}}, {"m": {"wrong": np.zeros(1, np.uint8)}}):
                with self.assertRaises(ValueError):
                    task.infer(bad)
            self.assertEqual(runtime.calls, calls)


class SourceInputMetadataTests(unittest.TestCase):
    def test_source_x5_rgb_nhwc_descriptor_preserves_packed_transport(self):
        selection = resolve_selection("x5")
        runtime, _ = fake_runtime(selection)
        runtime.input_shapes = {"input": (1, 640, 640, 3)}
        runner = build_runner(
            selection,
            runtime_loader=lambda: SimpleNamespace(HB_HBMRuntime=lambda p: runtime),
        )
        task = YOLOE(selection, runner=runner)
        prepared = task.preprocess(np.zeros((320, 640, 3), np.uint8))
        self.assertEqual(prepared.tensors["m"]["input"].shape, (614400,))
        task.infer(prepared)
        self.assertEqual(runtime.calls, 1)


class EmptyResultTests(unittest.TestCase):
    def test_empty_shapes_are_stable_for_all_protocols(self):
        for target, variant in [("x5", "11s"), ("s100", "11s"), ("s100p", "26n")]:
            selection = resolve_selection(target, variant=variant)
            runtime, data = fake_runtime(selection)
            for name, array in data.items():
                if name.startswith("cls_"):
                    array.fill(-30)
            runner = build_runner(
                selection,
                runtime_loader=lambda: SimpleNamespace(HB_HBMRuntime=lambda p: runtime),
            )
            result = YOLOE(selection, runner=runner).predict(
                np.zeros((37, 59, 3), np.uint8)
            )
            self.assertEqual(result.boxes.shape, (0, 4))
            self.assertEqual(result.scores.shape, (0,))
            self.assertEqual(result.class_ids.dtype, np.int64)
            if target == "x5":
                self.assertEqual(result.masks.shape, (0, 37, 59))
            else:
                self.assertEqual(result.masks, [])
