"""Validate real NV12 binding with synthetic SDK descriptors."""

from types import SimpleNamespace
from unittest import TestCase, mock
import numpy as np
from samples.vision.yolo26_reid.runtime.python import reid


class Fake:
    """Provide named tensors with the physical board input layouts."""

    def __init__(self, path, target):
        self.closed = False
        inputs = (
            {"images": (1, 3, 448, 448)}
            if target == "x5"
            else {"y": (1, 448, 448, 1), "uv": (1, 224, 224, 2)}
        )
        self.runtime = SimpleNamespace(
            model_names=["m"],
            input_names=list(inputs),
            input_shapes=inputs,
            input_dtypes=dict.fromkeys(inputs, np.uint8),
            output_names=["o"],
            output_shapes={"o": (1, 512)},
            output_dtypes={"o": np.float32},
        )

    def load(self):
        pass

    def run(self, inputs):
        self.inputs = inputs["m"]
        return {"m": {"o": np.ones((1, 512), self.runtime.output_dtypes["o"])}}

    def close(self):
        self.closed = True


class Runtime(TestCase):
    def test_infer_owns_reused_output(self):
        for target in ("x5", "s100", "s100p", "s600"):
            with mock.patch.object(reid, "RuntimeSession", Fake):
                model = reid.Yolo26ReID("fake", target)
            buffer = np.ones((1, 512), np.float32)
            model.session.run = mock.Mock(return_value={"m": {"o": buffer}})
            inputs = model.preprocess(np.zeros((20, 8, 3), np.uint8))
            first = model.infer(inputs)
            buffer.fill(2)
            second = model.infer(inputs)
            model.close()
            buffer.fill(0)
            np.testing.assert_array_equal(first["m"]["o"], 1)
            np.testing.assert_array_equal(second["m"]["o"], 2)

    def test_stages(self):
        for target in ("x5", "s100", "s100p", "s600"):
            with mock.patch.object(reid, "RuntimeSession", Fake):
                model = reid.Yolo26ReID("fake", target)
            session = model.session
            result = model.predict(np.ones((20, 8, 3), np.uint8))
            self.assertEqual(result.shape, (1, 512))
            self.assertEqual(result.dtype, np.float64)
            np.testing.assert_allclose(result, 1 / np.sqrt(512), rtol=1e-14)
            self.assertEqual(sum(v.size for v in session.inputs.values()), 448 * 672)
            for raw in (
                np.zeros((1, 512)),
                np.full((1, 512), np.inf),
                np.ones((512, 1)),
            ):
                with self.assertRaises(ValueError):
                    model.postprocess({"m": {"o": raw.astype(np.float32)}})
            model.close()
            model.close()
            self.assertTrue(session.closed)

    def test_quantization(self):
        for shape, axis in (
            ((1, 512), 1),
            ((1, 512, 1, 1), 1),
            ((1, 1, 1, 512), 3),
        ):
            with self.subTest(shape=shape):
                fake = Fake("", "s100")
                fake.runtime.output_shapes = {"o": shape}
                fake.runtime.output_dtypes = {"o": np.int8}
                fake.runtime.output_quants = {
                    "o": SimpleNamespace(
                        quant_type="SCALE",
                        scale=[1, 2] + [1] * 510,
                        zero_point=[1],
                        axis=axis,
                    )
                }
                with mock.patch.object(reid, "RuntimeSession", return_value=fake):
                    model = reid.Yolo26ReID("", "s100")
                raw = np.ones(shape, np.int8)
                raw.reshape(1, 512)[0, :2] = [4, 3]
                np.testing.assert_allclose(
                    model.postprocess({"m": {"o": raw}})[0, :2], [0.6, 0.8]
                )
                model.close()

    def test_packed_custom_input_name(self):
        fake = Fake("", "x5")
        fake.runtime.input_names = ["pixels"]
        fake.runtime.input_shapes = {"pixels": (1, 448, 448, 3)}
        fake.runtime.input_dtypes = {"pixels": np.uint8}
        with mock.patch.object(reid, "RuntimeSession", return_value=fake):
            model = reid.Yolo26ReID("fake", "x5")
        result = model.predict(np.ones((20, 8, 3), np.uint8))
        self.assertEqual(result.shape, (1, 512))
        self.assertEqual(list(fake.inputs), ["pixels"])
        self.assertEqual(fake.inputs["pixels"].size, 448 * 672)
        model.close()

    def test_reject_and_close(self):
        for field, value in [
            ("model_names", []),
            ("output_shapes", {"o": (512, 1)}),
            ("input_names", ["bad"]),
            ("output_names", [""]),
            ("output_dtypes", {"o": np.int8}),
        ]:
            fake = Fake("", "x5")
            setattr(fake.runtime, field, value)
            with (
                mock.patch.object(reid, "RuntimeSession", return_value=fake),
                self.assertRaises(ValueError),
            ):
                reid.Yolo26ReID("", "x5")
            self.assertTrue(fake.closed)
        for target, resize in [("unknown", 0), ("x5", 1), ("s100", 99)]:
            with self.assertRaises(ValueError):
                reid.Yolo26ReID("", target, resize)

    def test_no_save(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from samples.vision.yolo26_reid.runtime.python.main import main

        with (
            TemporaryDirectory() as tmp,
            mock.patch.object(reid, "RuntimeSession", Fake),
            mock.patch("builtins.print"),
        ):
            out = Path(tmp) / "out"
            args = ["--target", "x5", "--output", str(out)]
            main(args + ["--no-save"])
            self.assertFalse(out.exists())
            main(args)
            self.assertTrue((out / "embedding.json").is_file())
