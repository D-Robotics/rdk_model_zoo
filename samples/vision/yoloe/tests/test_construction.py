"""Check local PF construction without opening a model or loading an SDK."""

from types import SimpleNamespace
import unittest

from test_runtime import fake_runtime
from samples.vision.yoloe.runtime.python.cli import Config, resolve_selection
from samples.vision.yoloe.runtime.python.yoloe import YOLOE, build_runner


class ConstructionTests(unittest.TestCase):
    def test_local_dfl_runner_for_each_platform(self):
        for target in ("x5", "s100", "s100p", "s600"):
            with self.subTest(target=target):
                selection = resolve_selection(
                    target, variant="v8m", local_float_sha256="a" * 64,
                    model_path="local.bin" if target == "x5" else "local.hbm",
                )
                runtime, _ = fake_runtime(selection)
                runner = build_runner(
                    selection, runtime_loader=lambda: SimpleNamespace(HB_HBMRuntime=lambda path: runtime)
                )
                model = YOLOE(selection, runner=runner)
                self.assertEqual(model.contract.classes, 4585)
                self.assertEqual(model.selection.packed_nv12, target == "x5")
                with self.assertRaises(ValueError):
                    YOLOE(selection, Config(max_det=301), runner=runner)
                self.assertEqual(runtime.calls, 0)

    def test_unknown_target_fails_before_loading(self):
        with self.assertRaises(ValueError):
            resolve_selection("unknown", variant="11s")
