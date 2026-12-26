"""Real ONNX structure checks and calibration math; compiler tests use explicit doubles."""

from hashlib import sha256
import json
import re
import shlex
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import cv2
from samples.vision.yoloe.conversion.prepare import prepare_conversion
from samples.vision.yoloe.conversion.calibration import calibration_tensor
from utils.py_utils.yoloe26_geometry import prepare_rgb
from samples.vision.ultralytics_yolo.runtime.python.detect import (
    resize_with_transform,
)

ROOT = Path(__file__).resolve().parents[4]
LABELS = ROOT / "samples/vision/yoloe/test_data/classes.names"


def graph(path, variant="26n", integer=False, opset=17):
    import onnx
    from onnx import helper, TensorProto

    nodes = []
    outputs = []
    for stride in (8, 16, 32):
        for kind, channels in [
            ("cls", 4585),
            ("box", 4 if variant.startswith("26") else 64),
            ("mces", 32),
        ]:
            outputs.append(
                (f"{kind}_{stride}", (1, 640 // stride, 640 // stride, channels))
            )
    outputs.append(("protos", (1, 160, 160, 32)))
    for name, shape in outputs:
        dims = helper.make_tensor(name + "_dims", TensorProto.INT64, [4], shape)
        scalar = helper.make_tensor(
            name + "_value",
            TensorProto.INT32 if integer else TensorProto.FLOAT,
            [1],
            [0],
        )
        nodes += [
            helper.make_node("Constant", [], [name + "_shape"], value=dims),
            helper.make_node(
                "ConstantOfShape", [name + "_shape"], [name], value=scalar
            ),
        ]
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "synthetic-contract-only",
            [
                helper.make_tensor_value_info(
                    "images", TensorProto.FLOAT, [1, 3, 640, 640]
                )
            ],
            [
                helper.make_tensor_value_info(
                    n, TensorProto.INT32 if integer else TensorProto.FLOAT, s
                )
                for n, s in outputs
            ],
        ),
        opset_imports=[helper.make_opsetid("", opset)],
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


class CalibrationTests(unittest.TestCase):
    def test_x5_raw_vs_s_normalized_and_geometry(self):
        image = np.random.default_rng(8).integers(0, 256, (37, 59, 3), dtype=np.uint8)
        x5 = calibration_tensor(image, "x5", "11s")
        pixels, _ = resize_with_transform(image, (640, 640), 1)
        expected = np.ascontiguousarray(
            pixels[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32
        )
        np.testing.assert_array_equal(x5, expected)
        np.testing.assert_array_equal(
            calibration_tensor(image, "s100", "11s"), expected / 255
        )
        np.testing.assert_array_equal(
            calibration_tensor(image, "s100p", "26n"), prepare_rgb(image)
        )
        with self.assertRaises(ValueError):
            calibration_tensor(image, "s600", "26n")


class ConversionTests(unittest.TestCase):
    def test_x5_integer_classification_recipe(self):
        from samples.vision.yoloe.conversion.configuration import make_config
        from samples.vision.yoloe.conversion.calibration import LocalGraph

        names = ("small", "medium", "large")
        for variant in ("11s", "11m", "11l", "v8s", "v8m", "v8l"):
            config, _ = make_config(LocalGraph("x5", variant), self.root,
                                    {"softmax_nodes": []}, int16_convs=names)
            overrides = config["model_parameters"]["node_info"]
            self.assertEqual(overrides, {n: {"OutputType": "int16"} for n in names})
            cal = config["calibration_parameters"]
            if variant in ("11l", "v8s", "v8l"):
                self.assertEqual(cal["calibration_type"], "default")
                self.assertNotIn("max_percentile", cal)
            else:
                self.assertEqual(cal["max_percentile"], 0.99999)
        for target, variant in (("s100", "11s"), ("x5", "26n")):
            with self.assertRaises(ValueError):
                make_config(LocalGraph(target, variant), self.root,
                            {"softmax_nodes": []}, int16_convs=names)

    def test_x5_large_recipe_keeps_both_source_attention_overrides(self):
        from samples.vision.yoloe.conversion.configuration import make_config
        from samples.vision.yoloe.runtime.python.cli import resolve_selection

        names = [f"/model.10/m/m.{i}/attn/Softmax" for i in (0, 1)]
        for variant, expected in [
            ("11s", names[:1]),
            ("11m", names[:1]),
            ("11l", names),
        ]:
            config, warnings = make_config(
                resolve_selection("x5", variant=variant),
                self.root,
                {"softmax_nodes": names},
            )
            self.assertEqual(
                set(config["model_parameters"]["node_info"]), set(expected)
            )
            self.assertEqual(warnings, [])
        config, warnings = make_config(
            resolve_selection("x5", variant="11l"),
            self.root,
            {"softmax_nodes": names[:1]},
        )
        self.assertEqual(set(config["model_parameters"]["node_info"]), set(names[:1]))
        self.assertTrue(any(names[1] in warning for warning in warnings))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images = self.root / "images"
        self.images.mkdir()
        for name, value in [("b.png", 140), ("a.png", 33), ("c.png", 240)]:
            cv2.imwrite(str(self.images / name), np.full((37, 59, 3), value, np.uint8))
        self.onnx = self.root / "model.onnx"
        graph(self.onnx)

    def prepare(self, **kwargs):
        options = dict(
            onnx_path=self.onnx,
            names_path=LABELS,
            target="s100",
            variant="26n",
            images=self.images,
            output_dir=self.root / "out",
            sample_count=2,
        )
        options.update(kwargs)
        return prepare_conversion(**options)

    def test_config_only_snapshots_inputs_and_preserves_float_outputs(self):
        report = self.prepare()
        self.assertEqual(report["status"], "config_only")
        self.assertIsNone(report["observed_output_dtype"])
        import yaml

        config = yaml.safe_load((self.root / "out/config.yaml").read_text())
        self.assertNotIn("remove_node_type", config["model_parameters"])
        self.assertNotIn("remove_node_name", config["model_parameters"])
        self.assertEqual(config["model_parameters"]["march"], "nash-e")
        self.assertEqual(float(config["input_parameters"]["scale_value"]), 1 / 255)
        records = json.loads((self.root / "out/calibration.json").read_text())
        self.assertEqual([Path(r["source"]).name for r in records], ["a.png", "c.png"])
        tensor = np.load(
            self.root / "out/calibration" / records[0]["tensor"], allow_pickle=False
        )
        self.assertEqual(tensor.dtype, np.float32)
        self.assertLessEqual(float(tensor.max()), 1)
        self.assertTrue((self.root / "out/source/model.onnx").is_file())
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_x5_rejects_newer_opsets_before_staging(self):
        for opset in (12, 17):
            with self.subTest(opset=opset):
                graph(self.onnx, opset=opset)
                with self.assertRaisesRegex(ValueError, "X5.*opset"):
                    self.prepare(target="x5", local_graph=True)
                self.assertFalse((self.root / "out").exists())

    def test_x5_raw_file_and_source_softmax_override(self):
        graph(self.onnx, "11s", opset=11)
        report = self.prepare(target="x5", variant="11s")
        import yaml

        config = yaml.safe_load((self.root / "out/config.yaml").read_text())
        self.assertEqual(config["model_parameters"]["march"], "bayes-e")
        self.assertEqual(config["input_parameters"]["norm_type"], "data_scale")
        rows = json.loads((self.root / "out/calibration.json").read_text())
        tensor = np.fromfile(
            self.root / "out/calibration" / rows[0]["tensor"], dtype=np.float32
        ).reshape(1, 3, 640, 640)
        self.assertEqual(float(tensor.max()), 127)
        self.assertTrue(
            any(
                w.startswith("source attention node absent:")
                for w in report["warnings"]
            )
        )

    def test_local_pf_graph_has_no_published_asset_and_preserves_calibration_range(self):
        import yaml
        for board, march in (("x5", "bayes-e"), ("s100", "nash-e"), ("s100p", "nash-m"), ("s600", "nash-p")):
            with self.subTest(board=board):
                graph(self.onnx, opset=11 if board == "x5" else 17)
                dest = self.root / board
                report = self.prepare(target=board, local_graph=True, output_dir=dest)
                self.assertIsNone(report["source_asset_id"])
                self.assertEqual(report["status"], "config_only")
                config = yaml.safe_load((dest / "config.yaml").read_text())
                self.assertEqual(config["model_parameters"]["march"], march)
                rows = json.loads((dest / "calibration.json").read_text())
                path = dest / "calibration" / rows[0]["tensor"]
                image = cv2.imread(str(self.images / "a.png"))
                if board == "x5":
                    actual = np.fromfile(path, np.float32).reshape(1, 3, 640, 640)
                    self.assertEqual(float(actual.max()), 114)
                    actual /= 255
                else:
                    actual = np.load(path, allow_pickle=False)
                np.testing.assert_array_equal(actual, prepare_rgb(image))
        for opts in (dict(target="other"), dict(variant="26z")):
            with self.assertRaises(ValueError):
                self.prepare(local_graph=True, **opts)

    def test_invalid_graph_vocab_target_rejected_without_output(self):
        for kwargs in [
            dict(target="s600"),
            dict(variant="11s"),
            dict(sample_count=0),
            dict(compile_model=True, compiler=str(self.root / "missing-compiler")),
        ]:
            with self.assertRaises(ValueError):
                self.prepare(**kwargs)
            self.assertFalse((self.root / "out").exists())
        names = self.root / "bad.names"
        names.write_text("wrong")
        with self.assertRaises(ValueError):
            self.prepare(names_path=names)
        graph(self.onnx, integer=True)
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse((self.root / "out").exists())

    def test_fake_compiler_failure_and_success_are_not_precision_verification(self):
        compiler = self.root / "compiler"
        compiler.write_text(
            f'#!{sys.executable}\nimport sys\nprint("intentional compiler failure")\nsys.exit(7)\n'
        )
        compiler.chmod(0o755)
        result = self.prepare(compile_model=True, compiler=str(compiler))
        self.assertEqual(result["status"], "compile_failed")
        self.assertEqual(result["compiler"]["returncode"], 7)
        self.assertIn(
            "intentional compiler failure", (self.root / "out/compile.log").read_text()
        )
        compiler.write_text(
            f'#!{sys.executable}\nfrom pathlib import Path\nimport sys,yaml\nc=yaml.safe_load(Path(sys.argv[2]).read_text())["model_parameters"]\np=Path(c["working_dir"]);p.mkdir(parents=True)\n(p/(c["output_model_file_prefix"]+".hbm")).write_bytes(b"synthetic-not-a-model")\n'
        )
        result = self.prepare(
            output_dir=self.root / "second", compile_model=True, compiler=str(compiler)
        )
        self.assertEqual(result["status"], "compiled_unverified")
        for directory in ("out", "second"):
            root = self.root / directory
            report = json.loads((root / "conversion.json").read_text())
            compiler_record = report["compiler"]
            snapshot = root / compiler_record["config"]
            self.assertEqual(snapshot.name, "config.compiled.yaml")
            self.assertEqual(compiler_record["cwd"], ".")
            self.assertEqual(compiler_record["argv"][-1], snapshot.name)
            self.assertEqual(sha256(snapshot.read_bytes()).hexdigest(), compiler_record["config_sha256"])
            final = root / "config.yaml"
            self.assertEqual(sha256(final.read_bytes()).hexdigest(), report["config_sha256"])
            self.assertNotEqual(snapshot.read_bytes(), final.read_bytes())
            self.assertNotIn("/stage/", json.dumps(report))
        self.assertIsNone(result["observed_output_dtype"])
        self.assertEqual(result["board"], "not-run")
        self.assertEqual(len(result["artifact"]["sha256"]), 64)

    def test_bad_proto_and_unreadable_image_leave_honest_status(self):
        self.onnx.write_bytes(b"not-an-onnx-protobuf")
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse((self.root / "out").exists())
        graph(self.onnx)
        (self.images / "a.png").write_bytes(b"broken image")
        with self.assertRaisesRegex(ValueError, "Unreadable"):
            self.prepare()
        self.assertFalse((self.root / "out").exists())

    def test_calibration_rejects_validation_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlaps validation"):
            self.prepare(validation_images=self.images)
        self.assertFalse((self.root / "out").exists())

    def test_export_digest_checked_before_framework_import(self):
        from samples.vision.yoloe.conversion.export import export_checkpoint
        for digest in (None, "f" * 64):
            with self.assertRaisesRegex(ValueError, "weights-sha256"):
                export_checkpoint(weights=self.onnx,
                                  variant="26n", output_dir=self.root / "out", weights_sha256=digest)
        self.assertFalse((self.root / "out").exists())

    def test_pf_digests_and_opsets(self):
        from unittest.mock import patch
        from samples.vision.yoloe.conversion import export

        self.assertEqual(set(export.WEIGHTS_SHA256), set(export.VARIANTS))
        self.assertEqual(len(set(export.WEIGHTS_SHA256.values())), 11)
        for variant, digest in export.WEIGHTS_SHA256.items():
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
            with patch.object(export, "sha256_file", return_value=digest):
                self.assertEqual(export._verify_weights(self.onnx, variant, None), digest)
            for opset in (11, 17):
                args = export.build_parser().parse_args([
                    "--weights", str(self.onnx), "--variant", variant, "--opset", str(opset),
                    "--output-dir", str(self.root / "out")])
                self.assertEqual(args.opset, opset)
        actual = export.sha256_file(self.onnx)
        self.assertEqual(export._verify_weights(self.onnx, "v8s", actual.upper()), actual)
        with self.assertRaises(ValueError):
            export._verify_weights(self.onnx, "v8s", "")

    def test_local_recipes_round_trip_all_pf_variants(self):
        import yaml
        from samples.vision.yoloe.conversion.calibration import LocalGraph
        from samples.vision.yoloe.conversion.configuration import make_config
        from samples.vision.yoloe.conversion.export import VARIANTS

        self.assertEqual(len(set(VARIANTS)), 11)
        for target, march in zip(("x5", "s100", "s100p", "s600"),
                                 ("bayes-e", "nash-e", "nash-m", "nash-p")):
            for variant in VARIANTS:
                config, _ = make_config(LocalGraph(target, variant), self.root, {"softmax_nodes": []})
                encoded = yaml.safe_dump(config)
                self.assertEqual(yaml.safe_load(encoded), config)
                self.assertEqual(config["model_parameters"]["march"], march)
                self.assertIn(variant, config["model_parameters"]["output_model_file_prefix"])
                if target != "x5" and variant.startswith(("11", "v8")):
                    compiler = config["compiler_parameters"]
                    self.assertEqual(compiler["jobs"], 4)
                    self.assertEqual(compiler["optimize_level"], "O2")
                    self.assertNotIn("advice", compiler)
                    self.assertIs(compiler["extra_params"]["output_no_padding"], False)
                    self.assertIs(compiler["extra_params"]["input_no_padding"], True)
                    self.assertNotIn("remove_node_name", config["model_parameters"])

    def test_all_fourteen_target_variants_produce_reviewable_configs(self):
        from samples.vision.yoloe.runtime.python.cli import list_models
        from samples.vision.yoloe.conversion.configuration import MARCHES
        import yaml

        for target, variant, asset in list_models():
            graph(self.onnx, variant, opset=11 if target == "x5" else 17)
            directory = self.root / (target + "-" + variant)
            status = self.prepare(
                target=target, variant=variant, output_dir=directory, sample_count=1
            )
            config = yaml.safe_load((directory / "config.yaml").read_text())
            self.assertEqual(config["model_parameters"]["march"], MARCHES[target])
            self.assertEqual(status["source_asset_id"], asset.reference)
            self.assertEqual(status["status"], "config_only")
            self.assertIsNone(status["artifact"])
            self.assertFalse(
                any("remove_node" in name for name in config["model_parameters"])
            )

    def test_external_tensor_and_nonstatic_shapes_are_rejected(self):
        import onnx

        model = onnx.load(self.onnx)
        tensor = model.graph.node[1].attribute[0].t
        tensor.data_location = onnx.TensorProto.EXTERNAL
        tensor.external_data.add(key="location", value="untracked-weight.bin")
        self.onnx.write_bytes(model.SerializeToString())
        with self.assertRaisesRegex(ValueError, "External"):
            self.prepare()
        graph(self.onnx)
        model = onnx.load(self.onnx)
        model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
        self.onnx.write_bytes(model.SerializeToString())
        with self.assertRaises(ValueError):
            self.prepare()

    def test_documented_preparation_commands_run_without_compiler(self):
        graph(self.onnx, "11s", opset=17)
        blocks = []
        for language in ("README.md", "README_cn.md"):
            page = ROOT / "samples/vision/yoloe/conversion" / language
            candidates = [
                block
                for block in re.findall(r"```bash\n(.*?)```", page.read_text(), re.S)
                if "--sample-count 100" in block
            ]
            self.assertEqual(len(candidates), 1)
            blocks.append(candidates[0])
            command = "\n".join(
                line for line in candidates[0].splitlines() if not line.startswith("#")
            )
            argv = shlex.split(command.replace("\\\n", " "))
            replacements = {
                "python3": sys.executable,
                "/work/export11s-s/yoloe_11s_seg_pf.onnx": str(self.onnx),
                "/work/export11s-s/yoloe_11s_seg_pf.names": str(LABELS),
                "/work/calibration-images": str(self.images),
                "/work/yoloe11s-s100-config": str(self.root / language),
            }
            result = subprocess.run(
                [replacements.get(token, token) for token in argv],
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["status"], "config_only")
            self.assertIsNone(report["compiler"])
            self.assertEqual(report["calibration"]["actual"], 3)
        self.assertEqual(blocks[0], blocks[1])
