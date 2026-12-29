# Copyright (c) 2025 D-Robotics Corporation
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

"""Host regression tests for Ultralytics RDK export directories."""

from contextlib import redirect_stderr, redirect_stdout
import builtins
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from samples.vision.ultralytics_yolo.runtime.python import cli, main, rdk_bundle as bundle, spec


class BundleTests(unittest.TestCase):
    """Exercise actual preprocessing and decoding around fake SDK and CPU sessions."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'tiny_rdk_model'
        self.root.mkdir()
        self.meta = self.root / 'metadata.yaml'
        self.bin = self.root / 'tiny.bin'
        self.bin.touch()
        self.tail_path = self.root / 'tail.onnx'
        self.tail_path.touch()
        self.image = np.zeros((8, 16, 3), np.uint8)
        self.profile = cli.resolve_platform('x5')
        self.runner = Mock(model_names=['net'], input_names=['img'],
                           input_shapes={'img': (1, 3, 32, 32)},
                           input_dtypes={'img': np.uint8}, output_names=['feat'])
        self.runner.run.return_value = {'net': {'feat': np.arange(6, dtype=np.float32)}}
        self.tail = Mock()
        self.tail.run.return_value = [np.zeros((1, 6, 1), np.float32)]
        self.tail.get_inputs.return_value = [SimpleNamespace(name='feat', shape=[1, 2, 3])]
        self.write_meta()

    def write_meta(self, task='detect', nms=None, **kw):
        data = dict(task=task, imgsz=32, names={1: 'bus', 0: 'car'}, args={'nms': nms})
        data.update(kw)
        self.meta.write_text(yaml.safe_dump(data))

    def config(self, **kw):
        return bundle.RdkBundleConfig(bundle.inspect_rdk_bundle(self.root), self.profile, **kw)

    def invoke(self, *options, task='detect', platform='x5', path=None):
        stream = io.StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            task_args = [] if task is None else ['--task', task]
            code = main.main(['--platform', platform, *task_args,
                              '--model-path', str(path or self.meta), *options])
        return code, stream.getvalue()

    def test_inspect(self):
        for path in (self.root, self.meta, self.bin):
            self.assertTrue(bundle.is_rdk_bundle_path(path))
            self.assertEqual(bundle.inspect_rdk_bundle(path).names, ('car', 'bus'))
        self.write_meta(imgsz=[32, 64], names=['a', 'b'])
        self.assertEqual(bundle.inspect_rdk_bundle(self.meta).imgsz, (32, 64))

    def test_explicit_bin_selection(self):
        other = self.root / 'other.bin'
        other.touch()
        for path in (self.root, self.meta):
            with self.assertRaisesRegex(cli.UnsupportedAssetError, 'exactly one'):
                bundle.inspect_rdk_bundle(path)
        self.assertEqual(bundle.inspect_rdk_bundle(other).bin_path, other)
        other.unlink()
        self.assertTrue(bundle.is_rdk_bundle_path(other))
        with self.assertRaisesRegex(cli.UnsupportedAssetError, 'Missing .bin file'):
            bundle.inspect_rdk_bundle(other)

    def test_invalid_files(self):
        self.tail_path.unlink()
        for task in ('detect', 'pose', 'segment', 'obb'):
            self.write_meta(task)
            with self.assertRaisesRegex(cli.UnsupportedAssetError, 'tail.onnx'):
                bundle.inspect_rdk_bundle(self.root)
        self.write_meta('classify')
        self.assertEqual(self.config().info.task, 'cls')
        extra = self.root / 'second.bin'
        extra.touch()
        with self.assertRaisesRegex(cli.UnsupportedAssetError, 'exactly one'):
            bundle.inspect_rdk_bundle(self.root)
        extra.unlink()
        self.bin.unlink()
        with self.assertRaisesRegex(cli.UnsupportedAssetError, 'exactly one'):
            bundle.inspect_rdk_bundle(self.root)
        self.bin.touch()
        self.meta.unlink()
        self.assertEqual(self.invoke('--dry-run')[0], 2)

    def test_invalid_metadata(self):
        for kw in (dict(task='semantic'), dict(task='depth'), dict(names={1: 'a'}),
                   dict(imgsz=31), dict(nms=True), dict(args='bad')):
            self.write_meta(**kw)
            self.assertEqual(self.invoke('--dry-run')[0], 2, kw)
        self.meta.write_text('[')
        self.assertEqual(self.invoke('--dry-run')[0], 2)

    def test_cli_conflicts(self):
        for platform in ('s100', 's100p', 's600'):
            self.assertIn('X5', self.invoke('--dry-run', platform=platform)[1])
        for option in (['--direct-ltrb'], ['--asset-id', 'custom']):
            self.assertIn(option[0], self.invoke('--dry-run', *option)[1])
        self.write_meta('segment')
        for task in ('detect', 'pose'):
            code, output = self.invoke('--dry-run', task=task, path=self.bin)
            self.assertEqual(code, 2)
            self.assertIn('Bundle task segment requires --task seg.', output)

    def test_inferred_tasks(self):
        ort = Mock()
        ort.InferenceSession.return_value = self.tail
        cases = [('segment', 'seg', [0, 10]), ('pose', 'pose', [12, 16, .75]),
                 ('obb', 'obb', [.625]), ('classify', 'cls', [])]
        for source, task, extras in cases:
            with self.subTest(task=task):
                self.write_meta(source, False, **({'kpt_shape': [1, 3]} if task == 'pose' else {}))
                if task == 'cls':
                    self.tail_path.unlink()
                    self.runner.run.return_value = {'net': {'feat': np.array([[.2, .8]], np.float32)}}
                else:
                    coords = [16, 16, 16, 8] if task == 'obb' else [8, 12, 24, 20]
                    self.tail.run.return_value = [np.array([[coords + [.875, 1] + extras]], np.float32)]
                    if task == 'seg':
                        self.tail.run.return_value.append(np.ones((1, 2, 8, 8), np.float32))
                code, output = self.invoke('--dry-run', task=None, path=self.bin)
                self.assertEqual(code, 0, output)
                self.assertRegex(output, rf'(?m)^  task +: {task}$')
                with patch.dict(sys.modules, onnxruntime=ort), patch.object(
                        main, 'require_execution_target'), patch('utils.py_utils.runtime.RuntimeSession') as session, patch(
                        'utils.py_utils.file_io.load_image', return_value=self.image), patch(
                        'utils.py_utils.inspect.print_model_info'), patch.object(main, 'present_result') as show, patch.object(
                        spec, 'default_resize_type', wraps=spec.default_resize_type) as resize:
                    session.return_value.runtime = self.runner
                    code, output = self.invoke(task=None, path=self.bin)
                    self.assertEqual(code, 0, output)
                    args = show.call_args.args[0]
                    self.assertEqual(args.task, task)
                    resize.assert_called_once_with(self.profile, task)
                    self.assertEqual(args.resize_type, cli.default_resize_type(self.profile, task))

    def test_dry_run(self):
        self.write_meta('segment', False)
        with patch('builtins.__import__', wraps=builtins.__import__) as imports:
            code, output = self.invoke('--dry-run', task='seg')
        modules = {call.args[0] for call in imports.call_args_list}
        self.assertFalse({'hbm_runtime', 'onnxruntime'} & modules)
        self.assertEqual(code, 0, output)
        for token in ('tiny.bin', 'tail.onnx', 'segment', '32', 'classes', 'NMS-free'):
            self.assertIn(token, output)

    def test_main_labels_and_cleanup(self):
        self.write_meta('classify')
        self.tail_path.unlink()
        self.runner.run.return_value = {'net': {'feat': np.array([[.2, .8]], np.float32)}}
        with patch.object(main, 'require_execution_target'), patch(
                'utils.py_utils.runtime.RuntimeSession') as session, patch(
                'utils.py_utils.file_io.load_image', return_value=self.image), patch(
                'utils.py_utils.inspect.print_model_info'), patch.object(main, 'present_result') as show:
            session.return_value.runtime = self.runner
            self.assertEqual(self.invoke(task='cls')[0], 0)
            self.assertEqual(show.call_args.args[-1], ['car', 'bus'])
            labels = self.root / 'labels.txt'
            labels.write_text('cat\ndog\n')
            self.assertEqual(self.invoke('--label-file', str(labels), task='cls')[0], 0)
            self.assertEqual(show.call_args.args[-1], ['cat', 'dog'])
            labels.write_text('cat\n')
            code, error = self.invoke('--label-file', str(labels), task='cls')
            self.assertEqual(code, 2)
            self.assertIn('do not match', error)
            self.assertEqual(self.runner.run.call_count, 2)
            self.assertEqual(self.runner.close.call_count, 3)

    def test_binding_and_close(self):
        with bundle.RdkBundleModel(self.config(), self.runner, self.tail) as model:
            model.set_scheduling_params(priority=2, bpu_cores=[0])
            self.runner.set_scheduling_params.assert_called_once_with(
                priority={'net': 2}, bpu_cores={'net': [0]})
            prepared = model.preprocess(self.image)
            packed = prepared['net']['img']
            self.assertEqual(packed.dtype, np.uint8)
            self.assertEqual(packed.shape, (1536,))
            model.infer(prepared)
            np.testing.assert_array_equal(self.tail.run.call_args.args[1]['feat'],
                                          np.arange(6).reshape(1, 2, 3))
            for name, shape in [('missing', [6]), ('feat', [7])]:
                self.tail.get_inputs.return_value = [SimpleNamespace(name=name, shape=shape)]
                with self.assertRaisesRegex(ValueError, name):
                    model.infer(prepared)
            self.tail.run.assert_called_once()
        model.close()
        self.runner.close.assert_called_once()
        self.tail.close.assert_called_once()

    def test_missing_ort(self):
        with patch.dict(sys.modules, onnxruntime=None), self.assertRaisesRegex(
                RuntimeError, 'onnxruntime'):
            bundle.RdkBundleModel(self.config(), self.runner)
        self.runner.close.assert_called_once()

    def test_classification(self):
        self.write_meta('classify')
        self.tail_path.unlink()
        with patch.dict(sys.modules, onnxruntime=None), bundle.RdkBundleModel(
                self.config(topk=1, resize_type=0), self.runner) as model:
            for shape in ((1, 2), (1, 2, 1, 1)):
                scores = np.array([.125, .875], np.float32).reshape(shape)
                self.runner.run.return_value = {'net': {'feat': scores}}
                self.assertEqual(model.predict(self.image), [(1, .875)])
                saved, = model.infer(model.preprocess(self.image))
                scores.flat[0] = np.nan
                self.assertEqual(saved.flat[0], .125)
                with self.assertRaises(ValueError):
                    model.predict(self.image)

    def spatial(self, task, end, extras=(), proto=None, **kw):
        self.write_meta(task, False if end else None, **kw)
        coords = [16, 16, 16, 8] if task == 'obb' or not end else [8, 12, 24, 20]
        rows = [coords + ([p, 1] if end else [.1, p]) + list(extras)
                for p in (.875, .25, .125)]
        pred = np.array(rows, np.float32)
        self.tail.run.return_value = [(pred if end else pred.T)[None]]
        if proto is not None:
            self.tail.run.return_value.append(proto)
        with bundle.RdkBundleModel(self.config(), self.runner, self.tail) as model:
            result = model.predict(self.image)
        count = 2 if end else 1
        if task != 'obb':
            boxes, scores, ids = result[:3]
            np.testing.assert_allclose(boxes, [[4, 2, 12, 6]] * count)
            np.testing.assert_array_equal(scores, [.875, .25][:count])
            np.testing.assert_array_equal(ids, [1] * count)
        return result

    def test_detection(self):
        for end in (False, True):
            self.spatial('detect', end)

    def test_segmentation(self):
        for end in (False, True):
            proto = np.ones((1, 2, 8, 8), np.float32)
            proto[:, 1, :, 4:] = -1
            masks = self.spatial('segment', end, [0, 10], proto)[3]
            self.assertEqual(len(masks), 2 if end else 1)
            self.assertEqual(masks[0].shape, (4, 8))
            self.assertTrue(masks[0][2, 1])
            self.assertFalse(masks[0][2, 6])

    def test_pose(self):
        for end in (False, True):
            for dim in (2, 3):
                xy, conf = self.spatial('pose', end, [12, 16, .75][:dim],
                                        kpt_shape=[1, dim])[3:]
                count = 2 if end else 1
                self.assertEqual(xy.shape, (count, 1, 2))
                self.assertEqual(conf.shape, (count, 1, 1))
                np.testing.assert_allclose(np.concatenate([xy, conf], -1)[0, 0],
                                           [6, 4, .75 if dim == 3 else 1])

    def test_obb(self):
        for end in (False, True):
            result = self.spatial('obb', end, [.625])
            self.assertEqual(len(result), 2 if end else 1)
            self.assertEqual(result[0], dict(rrect=(8, 4, 8, 4, .625), score=.875, id=1))

    def test_letterbox_rounding_and_padding(self):
        with bundle.RdkBundleModel(self.config(), self.runner, self.tail) as model:
            prepared = model.preprocess(np.zeros((5, 9, 3), np.uint8))
            self.assertEqual(prepared.transform.resized_size, (18, 32))
            self.assertEqual(prepared.transform.padding, (0, 7, 0, 7))
            from utils.py_utils import preprocess

            expected, _ = preprocess.bgr_to_nv12_planes(np.full((2, 2, 3), 114, np.uint8))
            self.assertEqual(prepared['net']['img'][0], expected.flat[0])
            with self.assertRaises(ValueError):
                model.preprocess(self.image.astype(np.float32))

    def test_classwise_and_empty(self):
        pred = np.array([[16, 16, 16, 8, .1, .9], [16, 16, 16, 8, .8, .1]], np.float32)
        self.tail.run.return_value = [pred.T[None]]
        with bundle.RdkBundleModel(self.config(), self.runner, self.tail) as model:
            self.assertEqual(set(model.predict(self.image)[2]), {0, 1})
            pred[:, 4:] = 0
            self.assertEqual(model.predict(self.image)[0].shape, (0, 4))

    def test_full_image_masks(self):
        proto = np.ones((1, 1, 8, 8), np.float32)
        for end in (False, True):
            self.write_meta('segment', False if end else None)
            row = [0, 8, 32, 24, .9, 1, 10] if end else [16, 16, 32, 16, .1, .9, 10]
            pred = np.array([row], np.float32)
            self.tail.run.return_value = [(pred if end else pred.T)[None], proto]
            with bundle.RdkBundleModel(self.config(), self.runner, self.tail) as model:
                mask = model.predict(self.image)[3][0]
                self.assertEqual(mask.shape, self.image.shape[:2])
                self.assertTrue(mask.all())

    def test_full_image_mask_edges_after_letterbox(self):
        """Full content boxes must retain the last row and column after integer slicing."""
        for h, w, size in ((8, 14, 32), (14, 14, 32), (480, 835, 640),
                           (480, 844, 640), (480, 868, 640)):
            self.write_meta('segment', False, imgsz=size)
            self.runner.input_shapes = {'img': (1, 3, size, size)}
            with self.subTest(h=h, w=w, size=size), bundle.RdkBundleModel(
                    self.config(), self.runner, self.tail) as model:
                prepared = model.preprocess(np.zeros((h, w, 3), np.uint8))
                left, top, right, bottom = prepared.transform.padding
                row = [left, top, size - right, size - bottom, .9, 1, 10]
                self.tail.run.return_value = [np.array([[row]], np.float32),
                                              np.ones((1, 1, size, size), np.float32)]
                boxes, _, _, masks = model.postprocess(model.infer(prepared), prepared.transform)
                self.assertEqual(masks[0].shape, (h, w))
                np.testing.assert_array_equal(boxes, [[0, 0, w, h]])
                self.assertTrue(masks[0].all())

    def test_export_84253_decode_mode_without_args_nms(self):
        """Read the top-level mode emitted by the X5 exporter."""
        args = dict(data='coco8.yaml', fraction=1.0, quantize=8)
        for end2end, mode in ((True, 'NMS-free'), (False, 'raw')):
            self.write_meta(args=args, end2end=end2end)
            code, text = self.invoke('--dry-run', task=None, path=self.bin)
            self.assertEqual(code, 0)
            self.assertIn(mode, text)
        self.write_meta(args=args, end2end=True)
        rows = np.zeros((1, 1000, 6), np.float32)
        rows[0, 0] = [8, 12, 24, 20, .9, 1]
        self.tail.run.return_value = [rows]
        with bundle.RdkBundleModel(self.config(), self.runner, self.tail) as model:
            boxes, scores, ids = model.predict(self.image)
        np.testing.assert_allclose(boxes, [[4, 2, 12, 6]])
        np.testing.assert_allclose(scores, [.9])
        np.testing.assert_array_equal(ids, [1])

    def test_reject_invalid_or_conflicting_decode_modes(self):
        """Reject malformed and contradictory spatial metadata."""
        for flag in ('false', 1, None, True):
            self.write_meta(end2end=flag)
            with self.assertRaisesRegex(cli.UnsupportedAssetError, 'end2end'):
                self.config()

    def test_segmentation_passthrough_owns_prototype(self):
        """Keep output1 valid after the BPU reuses its input to the tail."""
        self.write_meta('segment', args={'quantize': 8}, end2end=False)
        proto = np.ones((1, 32, 160, 160), np.float32)
        self.runner.run.return_value = {'output1': proto}
        self.tail.get_inputs.return_value = [SimpleNamespace(name='output1', shape=proto.shape)]
        self.tail.run.side_effect = lambda _, feed: [np.zeros((1, 38, 1), np.float32),
                                                   feed['output1'].view()]
        with bundle.RdkBundleModel(self.config(), self.runner, self.tail) as model:
            _, saved = model.infer(model.preprocess(self.image))
        proto.fill(0)
        self.assertEqual(saved.shape, proto.shape)
        self.assertTrue(np.all(saved == 1))

    def test_detection_passthrough_owns_predictions(self):
        self.write_meta(nms=False)
        raw = np.ones((1, 1, 6), np.float32)
        self.runner.run.return_value = {'feat': raw}
        self.tail.get_inputs.return_value = [SimpleNamespace(name='feat', shape=raw.shape)]
        self.tail.run.side_effect = lambda _, feed: [feed['feat'].view()]
        with bundle.RdkBundleModel(self.config(), self.runner, self.tail) as model:
            saved, = model.infer(model.preprocess(self.image))
        raw.fill(0)
        np.testing.assert_array_equal(saved, 1)

    def test_bad_output_contracts(self):
        self.write_meta(nms=False)
        with bundle.RdkBundleModel(self.config(), self.runner, self.tail) as model:
            for row in ([0, 1], [0, 0, 5, 5, .8, 2], [0, 0, 5, 5, .8, .5]):
                self.tail.run.return_value = [np.array([[row]], np.float32)]
                with self.assertRaises(ValueError):
                    model.predict(self.image)
            self.runner.run.return_value = {'feat': np.zeros(6, np.int8)}
            with self.assertRaisesRegex(ValueError, 'float32'):
                model.predict(self.image)

    def test_bad_input_contracts(self):
        for options in (dict(topk=0), dict(score_thres=-1), dict(nms_thres=2), dict(resize_type=3)):
            with self.assertRaises(ValueError):
                self.config(**options)
        self.runner.input_shapes = {'img': (1, 3, 16, 16)}
        with self.assertRaises(ValueError):
            bundle.RdkBundleModel(self.config(), self.runner, self.tail)
        self.runner.close.assert_called_once()

    def test_named_inputs_in_reverse_order(self):
        self.runner.run.return_value = {'net': {'a': np.ones(2, np.float32),
                                                'b': np.zeros(2, np.float32)}}
        self.tail.get_inputs.return_value = [SimpleNamespace(name=k, shape=[1, 2]) for k in 'ba']
        with bundle.RdkBundleModel(self.config(), self.runner, self.tail) as model:
            model.infer(model.preprocess(self.image))
        feed = self.tail.run.call_args.args[1]
        np.testing.assert_array_equal(feed['b'], [[0, 0]])
        np.testing.assert_array_equal(feed['a'], [[1, 1]])

    def test_directory_entry_and_cpu_provider(self):
        ort = Mock()
        ort.InferenceSession.return_value = self.tail
        self.write_meta(nms=False)
        self.tail.run.return_value = [np.array([[[8, 12, 24, 20, .9, 0]]], np.float32)]
        with patch.dict(sys.modules, onnxruntime=ort), patch.object(
                main, 'require_execution_target'), patch('utils.py_utils.runtime.RuntimeSession') as session, patch(
                'utils.py_utils.file_io.load_image', return_value=self.image), patch(
                'utils.py_utils.inspect.print_model_info'), patch.object(main, 'present_result') as show:
            session.return_value.runtime = self.runner
            code = main.main(['--platform', 'x5', '--task', 'detect', '--model-path', str(self.root)])
            self.assertEqual(code, 0)
            ort.InferenceSession.assert_called_once_with(str(self.tail_path), providers=['CPUExecutionProvider'])
            np.testing.assert_allclose(show.call_args.args[2][0], [[4, 2, 12, 6]])
            self.assertEqual(show.call_args.args[-1], ['car', 'bus'])

    def test_classification_nms_false_preserves_probabilities(self):
        self.write_meta('classify', False)
        self.tail_path.unlink()
        self.runner.run.return_value = {'feat': np.array([[.125, .875]], np.float32)}
        with bundle.RdkBundleModel(self.config(), self.runner) as model:
            self.assertEqual(model.predict(self.image), [(1, .875), (0, .125)])

    def test_classification_rejects_tail(self):
        self.write_meta('classify')
        with self.assertRaisesRegex(cli.UnsupportedAssetError, 'tail.onnx'):
            bundle.inspect_rdk_bundle(self.root)
        code, error = self.invoke('--dry-run', task='cls')
        self.assertEqual(code, 2)
        self.assertIn('tail.onnx', error)

    def test_metadata_overrides(self):
        for option, value in (('--input-shape', '32x64'), ('--classes-num', '3')):
            with self.subTest(option=option):
                code, error = self.invoke('--dry-run', option, value)
                self.assertEqual(code, 2)
                self.assertIn('conflicts with metadata.yaml', error)

    def test_tail_layout_and_flat_buffer(self):
        with bundle.RdkBundleModel(self.config(), self.runner, self.tail) as model:
            prepared = model.preprocess(self.image)
            data = np.arange(6, dtype=np.float32)
            for shape in ((1, 3, 2), (2, 3)):
                self.runner.run.return_value = {'feat': data.reshape(shape)}
                with self.assertRaisesRegex(ValueError, 'feat'):
                    model.infer(prepared)
            self.tail.run.assert_not_called()
            for shape in ((6,), (1, 2, 3)):
                self.runner.run.return_value = {'feat': data.reshape(shape)}
                model.infer(prepared)
                feed = self.tail.run.call_args.args[1]['feat']
                np.testing.assert_array_equal(feed, data.reshape(1, 2, 3))
                self.assertTrue(np.shares_memory(feed, data))

    def test_invalid_tail_dimensions(self):
        with bundle.RdkBundleModel(self.config(), self.runner, self.tail) as model:
            prepared = model.preprocess(self.image)
            for shape in (None, 6, [], [0], [-1, 6], ['batch', 6], [None, 6], [True, 6]):
                with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, 'feat'):
                    self.tail.get_inputs.return_value[0].shape = shape
                    model.infer(prepared)
            self.tail.run.assert_not_called()

    def test_odd_padding_inverse_geometry(self):
        image = np.zeros((6, 10, 3), np.uint8)
        for task, extra in (('segment', [10]), ('pose', [16, 15.5, .75]), ('obb', [.625])):
            self.write_meta(task, False, kpt_shape=[1, 3])
            coords = [16, 15.5, 32, 19] if task == 'obb' else [0, 6, 32, 25]
            outputs = [np.array([[coords + [.875, 1] + extra]], np.float32)]
            if task == 'segment':
                outputs.append(np.ones((1, 1, 32, 32), np.float32))
            self.tail.run.return_value = outputs
            with self.subTest(task=task), bundle.RdkBundleModel(
                    self.config(), self.runner, self.tail) as model:
                prepared = model.preprocess(image)
                self.assertEqual(prepared.transform.resized_size, (19, 32))
                self.assertEqual(prepared.transform.padding, (0, 6, 0, 7))
                result = model.postprocess(model.infer(prepared), prepared.transform)
                if task == 'obb':
                    np.testing.assert_allclose(result[0]['rrect'], [5, 3, 10, 6, .625])
                else:
                    np.testing.assert_array_equal(result[0], [[0, 0, 10, 6]])
                    if task == 'segment':
                        mask = result[3][0]
                        self.assertEqual(mask.shape, (6, 10))
                        self.assertTrue(mask.all())
                    else:
                        np.testing.assert_allclose(result[3], [[[5, 3]]])

    def test_lightweight_dry_run(self):
        script = """
import sys
for name in ('scipy', 'cv2', 'hbm_runtime', 'onnxruntime'):
    sys.modules[name] = None
from samples.vision.ultralytics_yolo.runtime.python.main import main
sys.exit(main(sys.argv[1:]))
"""
        hbm = self.root / 'tiny.hbm'
        hbm.touch()
        standalone = self.root.parent / 'tiny.bin'
        standalone.touch()
        self.assertFalse(bundle.is_rdk_bundle_path(standalone))
        for platform, path in (('x5', standalone), ('x5', self.bin), ('s600', hbm), ('x5', self.root)):
            with self.subTest(path=path):
                run = subprocess.run(
                    [sys.executable, '-c', script, '--platform', platform,
                     '--model-path', str(path), '--dry-run'],
                    cwd=Path(__file__).resolve().parents[4], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual('metadata.yaml' in run.stdout, path in (self.bin, self.root))

    def test_inference_errors_close_sessions(self):
        for stage, runtime, message in (('tail.onnx', self.tail, 'ORT run failed'),
                                        ('BPU', self.runner, 'SDK run failed')):
            self.runner.reset_mock(side_effect=True)
            self.tail.reset_mock(side_effect=True)
            runtime.run.side_effect = RuntimeError(message)
            with self.subTest(stage=stage), patch.object(main, 'require_execution_target'), patch(
                    'utils.py_utils.runtime.RuntimeSession') as session, patch.object(
                    bundle, '_load_tail', return_value=self.tail), patch(
                    'utils.py_utils.file_io.load_image', return_value=self.image), patch(
                    'utils.py_utils.inspect.print_model_info'):
                session.return_value.runtime = self.runner
                code, error = self.invoke()
                self.assertEqual(code, 2)
                self.assertIn(f'{stage} inference failed: {message}', error)
                self.assertNotIn('Traceback', error)
                self.runner.close.assert_called_once()
                self.tail.close.assert_called_once()
