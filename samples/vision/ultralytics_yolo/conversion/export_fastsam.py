# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export FastSAM-s/x to the direct-LTRB instance segmentation runtime."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import numpy as np
import onnxruntime as ort
import torch
from ultralytics import FastSAM
from ultralytics.nn.modules.head import Segment
from ultralytics.utils.tal import dist2bbox, make_anchors


def raw_heads(head, features):
    outputs = []
    for i, x in enumerate(features):
        n, _, h, w = x.shape
        bins = head.cv2[i](x).reshape(n, 4 * head.reg_max, h * w)
        distances = head.dfl(bins).reshape(n, 4, h, w)
        outputs.extend(t.permute(0, 2, 3, 1) for t in (head.cv3[i](x), distances, head.cv4[i](x)))
    return (*outputs, head.proto(features[0]).permute(0, 2, 3, 1))


@torch.no_grad()
def convert(weights, output, opset):
    if not weights.is_file() or output.exists():
        raise ValueError("Provide local weights and a new output path")
    model = FastSAM(str(weights)).model.float().eval().fuse()
    head = model.model[-1]
    size = int(model.args["imgsz"])
    if (type(head) is not Segment or head.nc != 1 or head.nm != 32 or head.end2end
            or (head.reg_max, size) not in ((16, 640), (26, 1024)) or head.stride.tolist() != [8, 16, 32]):
        raise ValueError("Expected FastSAM-s or FastSAM-x with the checkpoint image size")
    image = torch.rand(1, 3, size, size, generator=torch.Generator().manual_seed(26))
    prediction, info = model(image)
    if isinstance(prediction, tuple):
        prediction, proto = prediction
    else:
        proto = info["proto"] if isinstance(info, dict) else info[-1]
    head.forward = MethodType(raw_heads, head)
    names = [f"{kind}_{s}" for s in (8, 16, 32) for kind in ("cls", "box", "mces")] + ["protos"]
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "fastsam.onnx"
        torch.onnx.export(model, image, str(path), input_names=["images"], output_names=names,
                          opset_version=opset, dynamo=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        raw = session.run(names, {"images": image.numpy()})
        if not all(np.isfinite(t).all() for t in raw):
            raise ValueError("Nonfinite FastSAM outputs")
        levels = [torch.from_numpy(t).permute(0, 3, 1, 2) for t in raw[:-1]]
        anchors, scales = make_anchors(levels[::3], head.stride, 0.5)
        scores, boxes, masks = [torch.cat([t.flatten(2) for t in levels[i::3]], 2) for i in range(3)]
        xywh = dist2bbox(boxes, anchors.T, xywh=True, dim=1) * scales.T
        for key, actual, ref, tol in (
            ("xywh", xywh, prediction[:, :4], 0.02),
            ("scores", scores.sigmoid(), prediction[:, 4:5], 1e-5),
            ("masks", masks, prediction[:, 5:], 1e-4),
            ("protos", torch.from_numpy(raw[-1]).permute(0, 3, 1, 2), proto, 1e-4),
        ):
            torch.testing.assert_close(actual, ref, atol=tol, rtol=1e-4)
            print(f"{key} max_abs={(actual - ref).abs().max().item():.8g}")
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--opset", type=int, choices=(11, 17), default=17)
    args = parser.parse_args()
    convert(args.weights, args.output, args.opset)
