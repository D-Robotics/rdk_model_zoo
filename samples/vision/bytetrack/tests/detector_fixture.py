"""Synthetic X5 and S detector tensors for ByteTrack host tests."""

import types

import numpy as np


def facts(target="x5", dtype="float32"):
    size = 640 if target == "x5" else 672
    ins = (
        {"images": (1, 3, size, size)}
        if target == "x5"
        else {"images_y": (1, size, size, 1), "images_uv": (1, size // 2, size // 2, 2)}
    )
    names = ("small", "medium", "large")
    return dict(
        model_name="detector",
        input_names=tuple(ins),
        input_shapes=ins,
        input_dtypes={n: "uint8" for n in ins},
        output_names=names,
        output_shapes={n: (1, size // s, size // s, 255) for n, s in zip(names, (8, 16, 32))},
        output_dtypes={n: dtype for n in names},
        output_quants={
            n: types.SimpleNamespace(
                quant_type="SCALE" if dtype != "float32" else "NONE",
                scale=np.array([0.1], np.float32),
                zero_point=np.array([0]),
                axis=3,
            )
            for n in names
        },
    )


class FakeRuntime:
    def __init__(self, target="x5", dtype="float32"):
        self.facts = facts(target, dtype)
        self.model_names = ["detector"]
        for k, v in self.facts.items():
            if k != "model_name":
                setattr(self, k, {"detector": v})
        self.outputs = {
            n: np.full(shape, -80 if dtype != "float32" else -8.0, dtype=dtype)
            for n, shape in self.facts["output_shapes"].items()
        }
        # Three detections with distinct class / score / geometry across heads.
        for i, n in enumerate(self.facts["output_names"]):
            a = self.outputs[n].reshape(-1, 85)
            a[3 + i, :4] = 0
            a[3 + i, 4] = 6 if dtype == "float32" else 60
            a[3 + i, 5 + i] = 5 if dtype == "float32" else 50
        self.calls = []

    def run(self, x):
        self.calls.append(x)
        return {"detector": self.outputs}

    def set_scheduling_params(self, **kw):
        self.schedule = kw
