# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Direct LTRB segmentation prediction for fixed class sets."""
import json
import numpy as np

from samples.vision.ultralytics_yolo.evaluator.eval_yolo_seg import encode_instance_mask
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
from samples.vision.ultralytics_yolo.runtime.python.detect import resize_with_transform
from samples.vision.ultralytics_yolo.runtime.python.segment import (
    LTRBSegmentationContract, YOLO26Seg, YOLO26SegConfig, decode_segmentation,
)

CONF, NMS = 0.25, 0.7


def predictor(args, classes=1, conf=CONF):
    size = args.size
    keys = LTRBSegmentationContract(classes=classes).required_roles
    names = None
    if args.roles:
        names = json.loads(args.roles.read_text())
        if (not isinstance(names, dict) or set(names) != set(keys)
                or not all(isinstance(name, str) and name.strip() for name in names.values())
                or len(set(names.values())) != len(keys)):
            raise ValueError("Expected distinct segmentation outputs")
    elif args.backend == "onnx":
        names = {k: k for k in keys}
    contract = LTRBSegmentationContract(classes=classes, output_roles=names)
    if args.backend != "onnx":
        return YOLO26Seg(YOLO26SegConfig(str(args.model), classes_num=classes, input_shape=(size, size),
                         contract=contract, platform=resolve_platform(args.backend),
                         score_thres=conf, nms_thres=NMS)).predict
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
    image, = session.get_inputs()
    if image.shape != [1, 3, size, size] or set(names.values()) != {o.name for o in session.get_outputs()}:
        raise ValueError("Unexpected input size or segmentation tensor names")

    def predict(frame):
        canvas, transform = resize_with_transform(frame, (size, size))
        rgb = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        raw = session.run(list(names.values()), {image.name: rgb})
        return decode_segmentation(dict(zip(names, raw)), contract, transform, conf, NMS)
    return predict
