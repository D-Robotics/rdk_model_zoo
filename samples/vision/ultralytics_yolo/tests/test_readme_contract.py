# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Keep manual segmentation instructions consistent with runtime and export."""
from pathlib import Path
import unittest

from samples.vision.ultralytics_yolo.conversion import export_v9_seg
from samples.vision.ultralytics_yolo.runtime.python import cli

SAMPLE = Path(__file__).resolve().parents[1]


class SegmentationDocumentation(unittest.TestCase):
    def test_both_languages_explain_export_inference_and_scoring(self):
        for name in ('README.md', 'README_cn.md'):
            for directory in ('', 'conversion', 'evaluator', 'model', 'runtime/python'):
                doc = (SAMPLE / directory / name).read_text()
                self.assertEqual(doc.count('<a id="v9-direct-seg"></a>'), 1)
                if directory == 'model':
                    for target in ('x5', 's100', 's100p', 's600'):
                        ext = cli.resolve_platform(target).model_format
                        for variant in export_v9_seg.WEIGHTS:
                            self.assertIn(f'model/{target}/{variant}{ext}', doc)
                if directory == 'evaluator':
                    for command in ('capture', 'score'):
                        self.assertIn('eval_v9_seg ' + command, doc)
                if directory == 'runtime/python':
                    self.assertIn('--direct-ltrb', doc)

    def test_upstream_pins_match_both_variants(self):
        text = (SAMPLE / 'conversion/UPSTREAM_NOTICE.md').read_text()
        for variant, pin in export_v9_seg.WEIGHTS.items():
            self.assertIn(variant + '.pt', text)
            self.assertIn(pin, text)
