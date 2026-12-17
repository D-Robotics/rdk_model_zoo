"""Host-only tests. The board SDK is never required."""
from contextlib import redirect_stdout
import gzip
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

SAMPLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SAMPLE.parents[2]))
from samples.vision.sddf.evaluator.evaluate import read_boxes
from samples.vision.sddf.evaluator.perf import parse_runtime_log
from samples.vision.sddf.model.download import install
from samples.vision.sddf.runtime.python.cli import build_parser, save
from samples.vision.sddf.runtime.python.detect import SDDFDetector
from samples.vision.sddf.runtime.python.main import main
from utils.py_utils.assets import list_assets


class TestSDDF(unittest.TestCase):
    def test_release_and_cli(self):
        assets = {a.filename: a for a in list_assets("x5", "sddf")}
        self.assertEqual(len(assets), 3)
        records = json.loads((SAMPLE / "model/variants.json").read_text())
        self.assertEqual(len({(r["size"], r["precision"]) for r in records}), 3)
        self.assertEqual(len({r["sha256"] for r in records}), 3)
        for record in records:
            asset = assets[record["bin"]]
            self.assertEqual(asset.format, "bin")
            self.assertEqual(asset.sha256, record["sha256"])
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(main(["--list-models"]), 0)
            self.assertEqual(main(["--dry-run", "--variant", "l"]), 0)
        self.assertIn("614400 bytes | 87 classes", stdout.getvalue())
        self.assertIn("sddf-l-sf-glu-bpu.bin", stdout.getvalue())

    def test_preview(self):
        args = build_parser().parse_args([])
        self.assertFalse(args.show_score)
        self.assertEqual(args.threshold, 0.001)
        rows = [{"cls": i, "score": score, "xyxy": [x, 10, x+20, 30]}
                for i, (x, score) in enumerate([(10, 0.012), (10, 0.005), (60, 0.002)])]
        with tempfile.TemporaryDirectory() as folder, patch("cv2.putText") as draw:
            path = Path(folder)
            for flag, texts in [(False, ["Owl", "Fox"]), (True, ["Owl 1.20%", "Fox 0.20%"])]:
                with redirect_stdout(StringIO()):
                    save(rows, np.zeros((90, 90, 3), np.uint8), ["Owl", "Bird", "Fox"], path, flag)
                self.assertEqual([call.args[1] for call in draw.call_args_list], texts)
                draw.reset_mock()
                data = json.loads((path / "detections.json").read_text())
                self.assertEqual([d["score"] for d in data], [d["score"] for d in rows])

    @patch("samples.vision.sddf.model.download.list_assets")
    @patch("samples.vision.sddf.model.download.urlopen")
    def test_direct_download(self, request, mock_assets):
        data = b"sample BIN"
        digest = hashlib.sha256(data).hexdigest()
        record = dict(bin="test.bin", bytes=len(data), sha256=digest)
        mock_assets.return_value = (Mock(filename="test.bin", url="https://example.invalid/test.bin", sha256=digest),)
        def response(status, content):
            stream = BytesIO(content)
            stream.status = status
            return stream
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            path = Path(folder)
            for status, payload in [(404, data), (200, data[:-1]), (200, data + b"x")]:
                request.return_value = response(status, payload)
                with self.assertRaises(ValueError):
                    install(None, path, [record])
                self.assertFalse((path / "test.bin").exists())
            request.return_value = response(200, data)
            install(None, path, [record])
            self.assertEqual(request.call_args.args[0].full_url, "https://example.invalid/test.bin")
            self.assertEqual((path / "test.bin").read_bytes(), data)
            install(None, path, [record])
            self.assertEqual(request.call_count, 4)

    def test_bad_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            archive = folder / "bad.zip"
            archive.write_bytes(b"not a model")
            with self.assertRaisesRegex(ValueError, "Invalid ZIP"):
                install(archive, folder / "models", [])
            self.assertFalse((folder / "models").exists())

    def test_nv12(self):
        detector = SDDFDetector("unused")
        packed, geometry = detector.preprocess(np.zeros((320, 640, 3), np.uint8))
        self.assertEqual(geometry, (640, 320, 640, 320, 0, 160))
        self.assertEqual(packed.shape, (614400,))
        self.assertEqual(packed[0], 114)
        self.assertEqual(packed[640 * 160], 0)
        self.assertTrue(np.all(packed[640 * 640:] == 128))
        self.assertFalse(detector.session.loaded)
        with self.assertRaises(ValueError):
            detector.preprocess(None)

    def test_integrated_decode(self):
        detector = SDDFDetector("unused", threshold=0.5)
        outputs = {}
        for stride in (8, 16, 32):
            n = 640 // stride
            outputs[f"logits_{stride}"] = np.full((1, 87, n, n), -30, np.float32)
            outputs[f"dist_{stride}"] = np.zeros((1, n, n, 64), np.float32)
        outputs["logits_8"][0, 6:8, 40, 40] = [8, 7]
        outputs["logits_8"][0, 6, 40, 41] = 6
        session = detector.session = Mock()
        session.runtime.model_names = ["sddf"]
        session.runtime.input_shapes = {"sddf": {"images": (1, 640, 640, 3)}}
        session.runtime.input_dtypes = {"sddf": {"images": Mock()}}
        session.runtime.input_dtypes["sddf"]["images"].name = "NV12"
        session.run.return_value = {"sddf": outputs}
        rows = detector.predict(np.zeros((320, 640, 3), np.uint8))
        self.assertEqual([r["cls"] for r in rows], [6, 7])
        np.testing.assert_allclose(rows[0]["xyxy"], [264, 104, 384, 224])
        outputs["logits_8"].fill(-30)
        self.assertEqual(detector.predict(np.zeros((640, 640, 3), np.uint8)), [])
        with self.assertRaises(ValueError):
            SDDFDetector("unused", threshold=0)

    def test_missing_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.gz"
            with gzip.open(path, "wt") as stream:
                stream.write(json.dumps({"id": 1, "detections": []}))
            self.assertEqual(read_boxes(path, {1}), [])
            with self.assertRaisesRegex(ValueError, "Missing"):
                read_boxes(path, {1, 2})

    def test_parse_runtime_log(self):
        sample = (
            "[DNN] Runtime version = 1.24.5_(3.15.55 HBRT)\n"
            "Frame count is: 200\n"
            "Thread number is: 1\n"
            "Frame rate is: 21.612082\n"
            "Average latency is: 46.248905\n"
        )
        parsed = parse_runtime_log(sample, frames=200, threads=1)
        self.assertEqual(parsed["runtime_version"], "1.24.5_(3.15.55 HBRT)")
        self.assertAlmostEqual(parsed["fps"], 21.612082)
        with self.assertRaisesRegex(RuntimeError, "Runtime version"):
            parse_runtime_log(sample.replace("Runtime version", "Other"), frames=200, threads=1)
