# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Manual YOLOv9 direct heads share the production runtime session path."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from samples.vision.ultralytics_yolo.runtime.python import cli
from samples.vision.ultralytics_yolo.tests.test_yolo26_segmentation_binding import fixture


class ManualSegmentation(unittest.TestCase):
    def selection(self, target, path, *extra):
        profile = cli.resolve_platform(target)
        args = cli.build_parser().parse_args([
            '--task', 'seg', '--family', 'yolov9', '--model-path', str(path), *extra])
        plan = cli.describe_plan(profile, args)
        self.assertIsNone(plan['url'])
        return cli.prepare_runtime_model(profile, args)

    def test_dfl_remains_default_and_direct_head_validates_overrides(self):
        _, config = self.selection('s600', 'yolov9e-seg.hbm')
        self.assertIsNone(config.contract)
        for extra in (['--model-size', 's'], ['--mc', '16'], ['--classes-num', '1'],
                      ['--resize-type', '0'], ['--download'], ['--task', 'detect']):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.selection('s100', 'yolov9e-seg.hbm', '--direct-ltrb', *extra)

    @patch('utils.py_utils.runtime.RuntimeSession')
    def test_manual_targets_bind_renamed_heads_before_inference(self, session):
        with TemporaryDirectory() as tmp:
            for target in ('x5', 's100', 's100p', 's600'):
                _, raw, meta, _ = fixture(target, classes=80, size=640)
                renamed = {f'output{i}': tensor for i, tensor in enumerate(reversed(list(raw.values())))}
                runtime = SimpleNamespace(
                    model_names=['m'], input_names={'m': list(meta.input_names)},
                    input_shapes={'m': meta.input_shapes}, input_dtypes={'m': meta.input_dtypes},
                    output_names={'m': list(renamed)},
                    output_shapes={'m': {name: v.shape for name, v in renamed.items()}},
                    output_dtypes={'m': {name: v.dtype for name, v in renamed.items()}},
                    output_quants={'m': {}}, run=lambda inputs: {'m': renamed})
                session.return_value.runtime = runtime
                path = Path(tmp) / ('yolov9e-seg' + cli.resolve_platform(target).model_format)
                path.touch()
                model_type, config = self.selection(target, path, '--direct-ltrb')
                model = model_type(config)
                session.assert_called_with(str(path), target=target)
                frame = np.zeros((640, 640, 3), np.uint8)
                boxes, scores, classes, masks = model.predict(frame)
                np.testing.assert_array_equal(boxes, [[20, 20, 36, 36]])
                self.assertEqual((classes.tolist(), len(scores), masks[0].shape), ([0], 1, (16, 16)))
                raw['cls_8'].fill(-20)
                self.assertEqual(len(model.predict(frame)[0]), 0)
                runtime.model_names.append('duplicate')
                with self.assertRaisesRegex((ValueError, RuntimeError), 'model'):
                    model_type(config)

    def test_direct_ltrb_downloader_and_default_path_resolution(self):
        import io
        from contextlib import redirect_stdout
        from samples.vision.ultralytics_yolo.model import download

        for target, ext in (('x5', '.bin'), ('s100', '.hbm'), ('s100p', '.hbm'), ('s600', '.hbm')):
            profile = cli.resolve_platform(target)
            for size in ('c', 'e'):
                asset = cli.direct_ltrb_manifest_asset(profile, size)
                self.assertIn('model-zoo-web.oss-cn-beijing.aliyuncs.com', asset.url)
                self.assertEqual(len(asset.sha256), 64)
                args = cli.build_parser().parse_args([
                    '--platform', target, '--task', 'seg', '--family', 'yolov9',
                    '--model-size', size, '--direct-ltrb',
                ])
                plan = cli.describe_plan(profile, args)
                self.assertEqual(Path(plan['path']).parts[-2:], (target, f'yolov9{size}-seg{ext}'))
                self.assertEqual(plan['url'], asset.url)
        with TemporaryDirectory() as tmp:
            with patch('sys.argv', [
                'download.py', '--platform', 's600', '--family', 'yolov9',
                '--task', 'seg', '--direct-ltrb', '--model-dir', tmp, '--dry-run',
            ]), redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(download.main(), 0)
            text = stdout.getvalue()
            self.assertIn('s600/yolov9c-seg.hbm', text)
            self.assertIn('s600/yolov9e-seg.hbm', text)
            self.assertIn('model-zoo-web.oss-cn-beijing.aliyuncs.com', text)

    def test_all_and_listing_include_both_yolov9_heads(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from samples.vision.ultralytics_yolo.model import download

        for target in ('x5', 's100', 's100p', 's600'):
            profile = cli.resolve_platform(target)
            with redirect_stdout(StringIO()) as listing:
                cli.print_model_listing(profile)
            direct = [cli.direct_ltrb_manifest_asset(profile, size) for size in 'ce']
            for asset in direct:
                self.assertEqual(listing.getvalue().count(asset.reference), 1)
            for family in (None, 'yolov9', 'yolo11'):
                argv = ['download.py', '--platform', target, '--dry-run', '--all']
                if family:
                    argv.extend(['--family', family])
                with self.subTest(target=target, family=family), patch('sys.argv', argv), \
                        redirect_stdout(StringIO()) as out:
                    self.assertEqual(download.main(), 0)
                    urls = [line.strip() for line in out.getvalue().splitlines()
                            if line.strip().startswith('https://')]
                    for asset in direct:
                        self.assertEqual(urls.count(asset.url), int(family != 'yolo11'))
                    if family == 'yolov9':
                        self.assertEqual(len(urls), 6 if target == 's600' else 9)
