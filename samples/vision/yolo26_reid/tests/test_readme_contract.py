"""Keep six bilingual page outlines synchronized with YOLO26 SemSeg."""

from unittest import TestCase
from pathlib import Path
import re


class Outline(TestCase):
    def test_anchors(self):
        root = Path(__file__).resolve().parents[1]
        total = 0
        for sub in (
            "",
            "conversion",
            "model",
            "runtime/python",
            "runtime/cpp",
            "evaluator",
        ):

            def anchors(path):
                return re.findall('<a id="([^"]+)"></a>', path.read_text())

            expected = anchors(root.parent / "yolo26_semseg" / sub / "README.md")
            total += len(expected)
            for name in ("README.md", "README_cn.md"):
                self.assertEqual(anchors(root / sub / name), expected)
        self.assertEqual(total, 49)
