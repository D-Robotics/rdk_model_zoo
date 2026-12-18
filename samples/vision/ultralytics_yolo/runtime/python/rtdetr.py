# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""RT-DETR encoder + ONNX multi-scale decoder and global query-class top-k."""
import cv2
import numpy as np


def decode(queries, image_shape, threshold):
    if queries.shape != (1, 300, 84) or not np.isfinite(queries).all():
        raise ValueError("Expected a finite 300-query COCO tensor")
    scores = queries[0, :, 4:].reshape(-1)
    if np.any(scores < 0) or np.any(scores > 1):
        raise ValueError("Expected sigmoid probabilities")
    idx = np.argsort(-scores, kind="stable")[:300]
    idx = idx[scores[idx] > threshold]
    center = queries[0, idx // 80, :2]
    half = queries[0, idx // 80, 2:4] * 0.5
    height, width = image_shape[:2]
    boxes = np.concatenate((center - half, center + half), axis=1)
    extent = np.array([width, height, width, height], np.float32)
    return np.clip(boxes * extent, 0, extent), scores[idx], idx % 80


def board_encoder(path, target, channels):
    from samples.vision.ultralytics_yolo.runtime.python.backend import RuntimeMetadata, bind_nv12_inputs
    from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
    from utils.py_utils.image import bgr_to_nv12_planes
    from utils.py_utils.quantization import dequantize_tensor, validate_scale_quantization
    from utils.py_utils.runtime import RuntimeSession

    session = RuntimeSession(path, target=target)
    session.load()
    meta = RuntimeMetadata.from_runtime(session.runtime)
    binding = bind_nv12_inputs(resolve_platform(target), meta.model_name, meta.input_names, meta.input_shapes,
                               meta.input_dtypes, input_shape_override=(640, 640), allow_packed_nhwc=True)
    if len(meta.output_names) != 3:
        raise ValueError("Expected three pyramid levels")

    def run(image):
        tensors = session.run(binding.build(*bgr_to_nv12_planes(image)))[meta.model_name]
        levels = {}
        for name in meta.output_names:
            value = np.asarray(tensors[name])
            if value.dtype.kind in "iu":
                info = meta.output_quantization.get(name)
                validate_scale_quantization(info, value.shape)
                value = dequantize_tensor(value, info)
            if value.shape[-1] == channels:
                value = value.transpose(0, 3, 1, 2)
            if value.shape not in [(1, channels, s, s) for s in (80, 40, 20)]:
                raise ValueError(f"Unexpected RT-DETR encoder shape {value.shape}")
            levels[{80: "p3", 40: "p4", 20: "p5"}[value.shape[-1]]] = np.ascontiguousarray(value, np.float32)
        if len(levels) != 3:
            raise ValueError("Repeated RT-DETR pyramid level")
        return levels

    return run


def predictor(encoder, decoder, backend, threshold):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    dec = ort.InferenceSession(str(decoder), options, providers=["CPUExecutionProvider"])
    if backend == "onnx":
        enc = ort.InferenceSession(str(encoder), options, providers=["CPUExecutionProvider"])
        names = ["p3", "p4", "p5"]

        def run(image):
            rgb = image[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
            return dict(zip(names, enc.run(names, {"images": rgb})))
    else:
        pyramid = {x.name: x.shape for x in dec.get_inputs()}
        channels = pyramid["p3"][1]
        if channels not in (256, 384) or pyramid != {
                f"p{i}": [1, channels, size, size] for i, size in enumerate((80, 40, 20), 3)}:
            raise ValueError("Expected RT-DETR-L/X decoder feature maps")
        run = board_encoder(encoder, backend, channels)

    def predict(frame):
        image = cv2.resize(frame, (640, 640), interpolation=cv2.INTER_LINEAR)
        queries, = dec.run(["queries"], run(image))
        return decode(queries, frame.shape, threshold)

    return predict
