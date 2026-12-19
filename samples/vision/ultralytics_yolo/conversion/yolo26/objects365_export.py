# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Verify YOLO26 Objects365v1 one-to-one heads before publishing an ONNX graph."""
import argparse
import hashlib
import json
import tempfile
import types
from pathlib import Path

import numpy as np

STRIDES = (8, 16, 32)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layout(task):
    fields = [('scores', 365), ('boxes', 4)]
    if task == 'seg':
        fields.append(('mask_coefficient', 32))
    elif task != 'detect':
        raise ValueError('Expected detect or seg')
    shapes = {f'{name}_{s}': (1, 640 // s, 640 // s, channels)
              for s in STRIDES for name, channels in fields}
    if task == 'seg':
        shapes['proto'] = (1, 160, 160, 32)
    return shapes


def verify(task, outputs, reference):
    shapes = layout(task)
    if set(outputs) != set(shapes):
        raise ValueError('Unexpected output names')
    for name, shape in shapes.items():
        if outputs[name].shape != shape or not np.isfinite(outputs[name]).all():
            raise ValueError(f'Invalid tensor {name}')
    errors = {}
    for key in ('scores', 'boxes', 'mask_coefficient', 'proto'):
        if task == 'detect' and key in ('mask_coefficient', 'proto'):
            continue
        if key == 'proto':
            actual = outputs[key].transpose(0, 3, 1, 2)
        else:
            actual = np.concatenate([outputs[f'{key}_{s}'].transpose(0, 3, 1, 2).reshape(
                1, shapes[f'{key}_{s}'][-1], -1) for s in STRIDES], axis=2)
        expected = reference[key]
        if actual.shape != expected.shape or not np.isfinite(expected).all():
            raise ValueError(f'Invalid reference {key}')
        errors[key] = float(np.max(np.abs(actual - expected)))
        if key == 'scores':
            # Match the probability check in verify_ltrb, with an additional
            # bound on raw logits so saturated channels are checked too.
            np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=2e-4, err_msg=key)
            actual = np.exp(-np.logaddexp(0, -actual))
            expected = np.exp(-np.logaddexp(0, -expected))
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4, err_msg='probabilities')
            errors['probabilities'] = float(np.max(np.abs(actual - expected)))
        else:
            np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=1e-4, err_msg=key)
    return errors


def convert(weights, image, output, opset, task, pins, forward):
    import cv2
    import onnx
    import onnxruntime as ort
    import torch
    import ultralytics
    from ultralytics import YOLO
    from .batch_flex import adapt_calibration_batch8

    sha = digest(weights)
    if opset not in (11, 17) or sha != pins.get(weights.name) or output.exists():
        raise ValueError('Expected pinned checkpoint, opset 11/17 and new output directory')
    model = YOLO(str(weights), task='segment' if task == 'seg' else 'detect').model.float().eval()
    head = model.model[-1]
    labels = [model.names[i] for i in range(365)]
    encoded = json.dumps(dict(enumerate(labels)), indent=2).encode()
    if hashlib.sha256(encoded).hexdigest() != '1510dc28a4bbc6022ea187bb368049ab9fbacabc845c809a536932faa625eea4':
        raise ValueError('Unexpected Objects365v1 label order')
    required = ('one2one_cv2', 'one2one_cv3') + (('one2one_cv4',) if task == 'seg' else ())
    if (head.nc != 365 or head.reg_max != 1 or tuple(head.stride.tolist()) != STRIDES
            or any(getattr(head, k, None) is None for k in required)):
        raise ValueError('Expected a complete three-scale one-to-one branch')
    head.end2end = True
    bgr = cv2.imread(str(image))
    if bgr is None:
        raise ValueError('Unreadable test image')
    h, w = bgr.shape[:2]
    ratio = 640 / max(h, w)
    rgb = cv2.resize(bgr, (round(w * ratio), round(h * ratio)))[:, :, ::-1].copy()
    tensor = torch.full((1, 3, 640, 640), 127 / 255)
    h, w = rgb.shape[:2]
    y, x = (640 - h) // 2, (640 - w) // 2
    tensor[0, :, y:y+h, x:x+w] = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
    with torch.no_grad():
        raw = model(tensor)[1]['one2one']
        reference = {k: v.numpy() for k, v in raw.items() if k != 'feats'}
    head.forward = types.MethodType(forward, head)
    names = list(layout(task))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        graph = Path(tmp) / 'model.onnx'
        torch.onnx.export(model, tensor, str(graph), opset_version=opset, dynamo=False,
                          input_names=['images'], output_names=names)
        adapt_calibration_batch8(graph, task)
        onnx.checker.check_model(str(graph))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        engine = ort.InferenceSession(str(graph), options, providers=['CPUExecutionProvider'])
        values = engine.run(names, {'images': tensor.numpy()})
        errors = verify(task, dict(zip(names, values)), reference)
        manifest = dict(variant=weights.stem, task=task, dataset='Objects365v1', labels=labels,
                        checkpoint_sha256=sha, onnx_sha256=digest(graph), opset=opset,
                        input_side=640, strides=STRIDES, branch='one2one', outputs=layout(task),
                        test_image_sha256=digest(image), max_abs_error=errors,
                        mkldnn_enabled=torch.backends.mkldnn.enabled,
                        ultralytics=ultralytics.__version__, onnxruntime=ort.__version__)
        output.mkdir()
        graph.rename(output / graph.name)
        (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def main(task, pins, forward):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('weights', 'image', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--opset', type=int, choices=(11, 17), required=True)
    args = parser.parse_args()
    import torch
    torch.backends.mkldnn.enabled = False
    convert(**vars(args), task=task, pins=pins, forward=forward)
