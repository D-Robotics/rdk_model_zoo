"""Verify the YOLOE stage chain, per-image context and runner lifetime."""

from types import SimpleNamespace
from unittest import mock
import unittest
import numpy as np

from test_runtime import fake_runtime
from samples.vision.yoloe.runtime.python.cli import resolve_selection
from samples.vision.yoloe.runtime.python.yoloe import build_runner
from samples.vision.yoloe.runtime.python.yoloe import YOLOE


def _task(target, variant):
    selection = resolve_selection(target, variant=variant)
    runtime, _ = fake_runtime(selection)
    runner = build_runner(
        selection,
        runtime_loader=lambda: SimpleNamespace(HB_HBMRuntime=lambda p: runtime),
    )
    return YOLOE(selection, runner=runner), runtime


_TASKS = [
    ("x5", "11s"),
    ("s100", "11s"),
    ("s100p", "26n"),
]


class YoloEReadableStageTests(unittest.TestCase):
    def test_new_stage_names_and_predict_equality(self):
        for target, variant in _TASKS:
            with self.subTest(target=target, variant=variant):
                task, _ = _task(target, variant)
                image = np.zeros((320, 640, 3), np.uint8)
                prepared = task.preprocess(image)
                raw = task.infer(prepared)
                staged = task.postprocess(raw, prepared.context)
                predicted = task.predict(image)
                for name in ("boxes", "scores", "class_ids"):
                    np.testing.assert_array_equal(
                        getattr(staged, name), getattr(predicted, name))
                self.assertEqual(staged.mask_layout, predicted.mask_layout)
                self.assertGreater(len(predicted.boxes), 0)

    def test_context_closes_runner_once_even_on_error(self):
        task, runtime = _task("x5", "11s")
        runtime.close = mock.Mock()
        with self.assertRaisesRegex(ValueError, "nonempty"):
            with task as model:
                model.predict(np.empty((0, 0, 3), np.uint8))
        task.close()
        runtime.close.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            task.predict(np.zeros((32, 32, 3), np.uint8))

    def test_session_is_the_sole_owner_when_it_provides_close(self):
        selection = resolve_selection("x5")
        runtime, _ = fake_runtime(selection)
        runtime.close = mock.Mock()
        session = SimpleNamespace(load=mock.Mock(), runtime=runtime, close=mock.Mock())
        with mock.patch("utils.py_utils.platforms.require_execution_target"), \
                mock.patch("samples.vision.yoloe.runtime.python.yoloe.verify_asset_file"), \
                mock.patch("utils.py_utils.runtime.RuntimeSession", return_value=session):
            with YOLOE(selection) as model:
                runner = model.runner
        session.close.assert_called_once_with()
        runtime.close.assert_not_called()
        self.assertIsNone(runner.session)
        self.assertIsNone(runner.model)

    def test_invalid_metadata_closes_unbound_runtime(self):
        selection = resolve_selection("x5")
        runtime = SimpleNamespace(model_names=[], close=mock.Mock())
        with self.assertRaisesRegex(ValueError, "exactly one"):
            build_runner(selection, runtime_loader=lambda: SimpleNamespace(
                HB_HBMRuntime=lambda path: runtime))
        runtime.close.assert_called_once_with()

    def test_predict_executes_the_runner_exactly_once(self):
        for target, variant in _TASKS:
            with self.subTest(target=target, variant=variant):
                task, runtime = _task(target, variant)
                before = runtime.calls
                task.predict(np.zeros((37, 59, 3), np.uint8))
                self.assertEqual(runtime.calls, before + 1)

    def test_different_size_images_keep_their_own_geometry(self):
        task, _ = _task("s100", "11s")
        wide = np.full((200, 300, 3), 30, np.uint8)
        small = np.full((40, 28, 3), 200, np.uint8)
        for image in (wide, small):
            prepared = task.preprocess(image)
            staged = task.postprocess(task.infer(prepared), prepared.context)
            predicted = task.predict(image)
            for name in ("boxes", "scores", "class_ids"):
                np.testing.assert_array_equal(
                    getattr(staged, name), getattr(predicted, name))


if __name__ == "__main__":
    unittest.main()
