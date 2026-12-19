"""Guard the experimental PP-OCRv6 graph rewrite without requiring ONNX on boards."""
import unittest
from types import SimpleNamespace as Record

from samples.vision.paddle_ocr.conversion.ctc_logits import validate_head


class RecognitionHeadTests(unittest.TestCase):
    def setUp(self):
        dims = [Record(dim_value=n) for n in (1, 40, 18710)]
        self.tensor = Record(shape=Record(dim=dims), elem_type=1)
        output = Record(type=Record(tensor_type=self.tensor), name="scores")
        self.axis = Record(name="axis", i=2)
        self.node = Record(op_type="Softmax", domain="", attribute=[self.axis],
                           input=["logits"], output=["scores"])
        self.graph = Record(node=[self.node], output=[output])

    def test_class_axis(self):
        for self.axis.i in (2, -1):
            validate_head(self.graph)
        self.axis.i = 1
        with self.assertRaises(ValueError):
            validate_head(self.graph)

    def test_reject_other_heads(self):
        for obj, key, value in (
            (self.node, "output", ["other"]), (self.node, "domain", "custom"),
            (self.node, "op_type", "Sigmoid"), (self.node, "attribute", []),
            (self.tensor, "elem_type", 10), (self.tensor.shape.dim[-1], "dim_value", 1000),
            (self.graph, "output", []), (self.graph, "node", []),
        ):
            with self.subTest(key=key):
                previous = getattr(obj, key)
                setattr(obj, key, value)
                with self.assertRaises(ValueError):
                    validate_head(self.graph)
                setattr(obj, key, previous)
