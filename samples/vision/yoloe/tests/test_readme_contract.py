"""Protect paired navigation, release scope and mask semantics."""

from pathlib import Path
import re
import unittest


SAMPLE = Path(__file__).resolve().parents[1]


class ReadmeContractTests(unittest.TestCase):
    def test_bilingual_sections_and_release_boundaries(self):
        for directory in (".", "conversion", "runtime/python", "runtime/cpp", "test_data"):
            with self.subTest(directory=directory):
                pages = [(SAMPLE / directory / name).read_text(encoding="utf-8")
                         for name in ("README.md", "README_cn.md")]
                anchors = [re.findall(r'<a id="([^"]+)"></a>', page) for page in pages]
                self.assertTrue(anchors[0])
                self.assertEqual(anchors[0], anchors[1])
                self.assertEqual(len(anchors[0]), len(set(anchors[0])))
                if directory == "test_data":
                    self.assertEqual(anchors[0], ["files", "source-license", "run"])
                for page in pages:
                    if directory in (".", "conversion"):
                        for token in ("11{s,m,l}", "v8{s,m,l}", "24", "Quarantine",
                                      "26{n,s,m,l,x}", "ultralytics==8.4.127",
                                      "one2one_cv3", "lrpc.vocab"):
                            self.assertIn(token, page)
                    if directory.startswith("runtime/"):
                        for token in ("X5 DFL", "S11", "E26", "uint8 {0, 1}", "ROI"):
                            self.assertIn(token, page)
