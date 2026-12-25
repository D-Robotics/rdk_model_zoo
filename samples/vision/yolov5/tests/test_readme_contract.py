"""Check the bilingual manual model and example-data workflow against the CLIs."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from samples.vision.yolov5.runtime.python.cli import resolve_segmentation

SAMPLE = Path(__file__).resolve().parents[1]
ROOT = SAMPLE.parents[2]
TARGETS = ("x5", "s100", "s100p", "s600")


class SegmentationReadmeContract(unittest.TestCase):
    def test_bilingual_anchors_and_directories(self):
        required = {
            SAMPLE: {"overview", "directory", "support-matrix", "prerequisites",
                     "quickstart", "segment-quickstart", "expected-results",
                     "entry-points", "license"},
            SAMPLE / "model": {"artifacts", "directory", "preparation", "segment-artifacts",
                               "segment-preparation", "accompanying-files", "local-paths",
                               "formats-checksums"},
            SAMPLE / "test_data": {"overview", "directory", "source", "usage"},
        }
        first_lines = ("English | [简体中文](README_cn.md)", "[English](README.md) | 简体中文")
        for folder, mandatory in required.items():
            anchors = []
            for name, language_line in zip(("README.md", "README_cn.md"), first_lines):
                text = (folder / name).read_text()
                self.assertEqual(text.splitlines()[0], language_line)
                found = re.findall(r'<a id="([^"]+)"></a>', text)
                self.assertEqual(len(found), len(set(found)), folder)
                self.assertTrue(mandatory <= set(found), folder)
                self.assertEqual(found[1], "directory")
                anchors.append(found)
                for link in re.findall(r'\]\(([^)]+)\)', text):
                    if link.startswith(("http://", "https://")):
                        continue
                    path, _, anchor = link.partition("#")
                    destination = folder / path if path else folder / name
                    self.assertTrue(destination.is_file(), link)
                    if anchor:
                        self.assertIn(anchor, re.findall(r'<a id="([^"]+)"></a>', destination.read_text()), link)
            self.assertEqual(*anchors, folder)

    def test_manual_model_paths_match_all_runtime_combinations(self):
        for name in ("README.md", "README_cn.md"):
            text = (SAMPLE / "model" / name).read_text()
            self.assertIn("sha256: null (unknown)", text)
            for target in TARGETS:
                for size in "nsmlx":
                    selection = resolve_segmentation(target, f"{size}-v7.0")
                    expected = selection.model_path.relative_to(SAMPLE / "model")
                    self.assertIn(f"`{expected.as_posix()}`", text)

    def test_model_copy_example_checks_manifest_and_hash(self):
        # Execute the exact README Python snippet using a synthetic compiler receipt.
        readmes = [(SAMPLE / "model" / name).read_text()
                   for name in ("README.md", "README_cn.md")]
        snippets = [re.search(r"<<'PYCODE'\n(.*?)\nPYCODE", text, re.S).group(1)
                    for text in readmes]
        self.assertEqual(*snippets)
        for target in TARGETS:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                output = path / "compiled"
                output.mkdir()
                extension = "bin" if target == "x5" else "hbm"
                artifact = output / f"generated.{extension}"
                artifact.write_bytes(b"synthetic compiled file")
                receipt = {
                    "platform": target, "artifact": artifact.name,
                    "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                }
                manifest = output / "conversion-manifest.json"
                manifest.write_text(json.dumps(receipt))
                command = [sys.executable, "-c", snippets[0], str(output), target, "n", extension]
                run = subprocess.run(command, cwd=path, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                copied = path / f"samples/vision/yolov5/model/{target}/yolov5n-seg.{extension}"
                self.assertEqual(copied.read_bytes(), artifact.read_bytes())
                receipt["artifact_sha256"] = "0" * 64
                manifest.write_text(json.dumps(receipt))
                run = subprocess.run(command, cwd=path, capture_output=True, text=True)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("SHA-256 mismatch", run.stderr)

    def test_four_board_dry_runs_match_manual_paths(self):
        for target in TARGETS:
            for runtime in ("python/main.py", "cpp/launcher.py"):
                with self.subTest(target=target, runtime=runtime):
                    path = SAMPLE / "runtime" / runtime
                    command = [sys.executable, str(path), "--task", "segment", "--target",
                               target, "--variant", "n-v7.0", "--dry-run"]
                    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    data = json.loads(run.stdout)
                    expected = resolve_segmentation(target, "n-v7.0").model_path
                    self.assertEqual(Path(data["model_path"]), expected)
                    self.assertEqual(data["max_det"], 100)
                    self.assertEqual(data["board_status"], "not-run")
                    self.assertEqual(data["artifact_status"], "download")
                    custom = "custom.bin" if target == "x5" else "custom.hbm"
                    manual = subprocess.check_output(
                        [*command, "--model-path", custom], cwd=ROOT, text=True
                    )
                    self.assertEqual(json.loads(manual)["artifact_status"], "manual")

    def test_example_inputs_and_labels(self):
        data = SAMPLE / "test_data"
        coco = ROOT / "datasets" / "coco"
        for name in ("bus.jpg", "kite.jpg"):
            self.assertEqual((data / name).read_bytes(), (coco / "assets" / name).read_bytes())
        labels = (data / "coco_classes.names").read_text().splitlines()
        self.assertEqual(len(labels), 80)
        self.assertEqual(labels, (coco / "coco_classes.names").read_text().splitlines())
