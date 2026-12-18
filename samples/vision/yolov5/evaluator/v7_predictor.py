# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""COCO predictor for the 640x640 raw-F32 YOLOv5 v7 S-board conversion."""

import numpy as np

from samples.vision.yolov5.runtime.python.detection import (
    ANCHORS, STRIDES, classwise_nms, decode_outputs, filter_predictions,
    resized_image, scale_coords_back,
)

SHAPES = [(1, 640 // s, 640 // s, 255) for s in STRIDES]


def postprocess(outputs, original_shape, score, nms):
    if len(outputs) != 3:
        raise ValueError("Expected exactly three YOLOv5 heads")
    names = []
    for shape in SHAPES:
        matches = [name for name, value in outputs.items() if value.shape == shape]
        if len(matches) != 1:
            raise ValueError(f"Expected one NHWC head of shape {shape}")
        values = outputs[matches[0]]
        if values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError("Expected finite float32 logits")
        names.append(matches[0])
    anchors = np.asarray(ANCHORS, np.float32).reshape(3, 3, 2)
    pred = decode_outputs(names, outputs, STRIDES, anchors)
    boxes, scores, ids = filter_predictions(pred, score)
    keep = np.asarray(classwise_nms(boxes, scores, ids, nms), dtype=int)
    keep = keep[np.argsort(-scores[keep], kind="stable")[:100]]
    h, w = original_shape
    return scale_coords_back(boxes[keep], w, h, 640, 640, 0), scores[keep], ids[keep]


def predictor(model, backend, score, nms):
    if backend == "onnx":
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        image, = session.get_inputs()
        if image.shape != [1, 3, 640, 640] or image.type != "tensor(float)":
            raise ValueError("Expected float RGB input at 640x640")
        names = [v.name for v in session.get_outputs()]

        def forward(bgr):
            rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
            return dict(zip(names, session.run(names, {image.name: rgb})))
    else:
        if backend not in ("s100", "s100p", "s600"):
            raise ValueError("Use S series hardware for the class-wise v7 evaluation")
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
                                   meta.input_shapes, meta.input_dtypes, input_shape_override=(640, 640))

        def forward(bgr):
            return session.run(binding.build(*bgr_to_nv12_planes(bgr)))[meta.model_name]

    def predict(frame):
        return postprocess(forward(resized_image(frame, 640, 640, 0)), frame.shape[:2], score, nms)

    return predict
