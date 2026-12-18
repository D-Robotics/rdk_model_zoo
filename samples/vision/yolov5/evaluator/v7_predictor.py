# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""COCO predictor for the YOLOv3 and P5/P6 raw-F32 YOLOv5 v7 conversion."""

import numpy as np

from samples.vision.yolov5.runtime.python.detection import (
    ANCHORS, STRIDES, classwise_nms, decode_outputs, filter_predictions,
    resized_image, scale_coords_back,
)

SHAPES = [(1, 640 // s, 640 // s, 255) for s in STRIDES]


TINY_ANCHORS = (10,14,23,27,37,58,81,82,135,169,344,319)
P6_ANCHORS = (19,27,44,40,38,94,96,68,86,152,180,137,
              140,301,303,264,238,542,436,615,739,380,925,792)


def postprocess(outputs, original_shape, score, nms, *, p6=False, v3=None):
    if v3 is not None and (p6 or v3 not in ("base", "spp", "tiny")):
        raise ValueError("Invalid YOLOv3 configuration")
    side = 1280 if p6 else 640
    strides = (16, 32) if v3 == "tiny" else (8, 16, 32, 64) if p6 else STRIDES
    if len(outputs) != len(strides):
        raise ValueError(f"Expected {len(strides)} v7 heads")
    names = []
    for stride in strides:
        shape = (1, side // stride, side // stride, 255)
        matches = [name for name, value in outputs.items() if value.shape == shape]
        if len(matches) != 1:
            raise ValueError(f"Expected one NHWC head of shape {shape}")
        values = outputs[matches[0]]
        if values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError("Expected finite float32 logits")
        names.append(matches[0])
    anchors = np.asarray(TINY_ANCHORS if v3 == "tiny" else P6_ANCHORS if p6 else ANCHORS, np.float32).reshape(len(strides), 3, 2)
    pred = decode_outputs(names, outputs, strides, anchors)
    boxes, scores, ids = filter_predictions(pred, score)
    keep = np.asarray(classwise_nms(boxes, scores, ids, nms), dtype=int)
    keep = keep[np.argsort(-scores[keep], kind="stable")[:100]]
    h, w = original_shape
    return scale_coords_back(boxes[keep], w, h, side, side, 0), scores[keep], ids[keep]


def predictor(model, backend, score, nms, *, p6=False, v3=None):
    if v3 is not None and (p6 or v3 not in ("base", "spp", "tiny")):
        raise ValueError("Invalid YOLOv3 configuration")
    side = 1280 if p6 else 640
    if backend == "onnx":
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        image, = session.get_inputs()
        if image.shape != [1, 3, side, side] or image.type != "tensor(float)":
            raise ValueError(f"Expected float RGB input at {side}x{side}")
        names = [v.name for v in session.get_outputs()]

        def forward(bgr):
            rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
            return dict(zip(names, session.run(names, {image.name: rgb})))
    else:
        if backend not in ("s100", "s100p", "s600") and not ((p6 or v3) and backend == "x5"):
            raise ValueError("Unsupported v7 variant and board combination")
        from samples.vision.ultralytics_yolo.runtime.python.backend import RuntimeMetadata, bind_nv12_inputs
        from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
        from utils.py_utils.image import bgr_to_nv12_planes
        from utils.py_utils.runtime import RuntimeSession
        session = RuntimeSession(model, target=backend)
        session.load()
        meta = RuntimeMetadata.from_runtime(session.runtime)
        if len(meta.model_names) != 1:
            raise ValueError("Expected a standalone detector")
        binding = bind_nv12_inputs(resolve_platform(backend), meta.model_name, meta.input_names,
                                   meta.input_shapes, meta.input_dtypes, input_shape_override=(side, side))

        def forward(bgr):
            return session.run(binding.build(*bgr_to_nv12_planes(bgr)))[meta.model_name]

    def predict(frame):
        return postprocess(forward(resized_image(frame, side, side, 0)), frame.shape[:2], score, nms, p6=p6, v3=v3)

    return predict
