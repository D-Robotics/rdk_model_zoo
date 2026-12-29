"""Check call order and frame-local stage arguments."""

from unittest import TestCase
from samples.vision.yolo26_reid.runtime.python.reid import Yolo26ReID


class Stages(TestCase):
    def test_dataflow(self):
        model = object.__new__(Yolo26ReID)
        calls = []

        def preprocess(image):
            calls.append(("preprocess", image))
            return image + 1

        def infer(inputs):
            calls.append(("infer", inputs))
            return inputs * 2

        def postprocess(outputs):
            calls.append(("postprocess", outputs))
            return outputs + 1

        model.preprocess = preprocess
        model.infer = infer
        model.postprocess = postprocess
        self.assertEqual(model.predict(3), 9)
        self.assertEqual(
            calls,
            [("preprocess", 3), ("infer", 4), ("postprocess", 8)],
        )
