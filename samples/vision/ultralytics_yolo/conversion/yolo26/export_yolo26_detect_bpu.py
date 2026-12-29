# Copyright (c) 2025 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
"""YOLO26 Detection ONNX Export Script.

This script exports a YOLO26 detection model to a BPU-optimized ONNX format.
It modifies the `Detect` head to output raw feature maps in NHWC layout.

Usage:
    python3 export_yolo26_detect_bpu.py --weights yolo26n.pt --output yolo26n_det_bpu.onnx
"""
import os
import shutil
import argparse

try:
    from workflow import export_defaults
    from batch_flex import adapt_calibration_batch8
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from workflow import export_defaults
    sys.path.insert(0, os.path.dirname(__file__))
    from batch_flex import adapt_calibration_batch8

def main():
    """Main entry point for detection model export."""
    parser = argparse.ArgumentParser(description='YOLO26 Detect Export Script')
    parser.add_argument('--weights', '--pt', type=str, required=True, help='Path to YOLO26 .pt model')
    parser.add_argument('--output', type=str, default='yolo26_det_bpu.onnx', help='Output ONNX path')
    parser.add_argument('--imgsz', type=int, default=640, help='Input image size')
    parser.add_argument('--platform', choices=['x5', 's100', 's100p', 's600'], default='x5')
    parser.add_argument('--opset', '--optse', type=int, default=None)
    parser.add_argument('--simplify', type=int, choices=[0, 1], default=None)
    parser.add_argument('--require-local', action='store_true',
                        help='fail unless --weights already exists locally')
    args = parser.parse_args()
    if args.require_local and not os.path.isfile(args.weights):
        parser.error(f'checkpoint does not exist locally: {args.weights}')
    default_opset, default_simplify = export_defaults(args.platform, 'yolo26')
    export_bpu_onnx(
        args.weights, args.output, args.imgsz,
        opset=args.opset if args.opset is not None else default_opset,
        simplify=bool(args.simplify) if args.simplify is not None else default_simplify,
    )

def bpu_detect_forward(self, x):
    """Modified forward method for YOLO26 Detect Head (BPU-Optimized).

    Args:
        x (List[torch.Tensor]): Input feature maps from the neck.

    Returns:
        List[torch.Tensor]: A list of 6 tensors (for 3 scales): [Cls, Box] * 3.
        Layout is NHWC.
    """
    res = []
    # YOLO26 is end-to-end: the one2one branch is the deployment head. Newer
    # ultralytics releases keep the attributes but set them to None in
    # Detect.fuse(), so probe by value — not by hasattr — and never let a
    # silently-switched head reach the exporter.
    box_layers = getattr(self, 'one2one_cv2', None)
    cls_layers = getattr(self, 'one2one_cv3', None)
    if box_layers is None or cls_layers is None:
        box_layers, cls_layers = self.cv2, self.cv3
    if box_layers is None or cls_layers is None:
        raise RuntimeError(
            'YOLO26 export: neither the one2one nor the one2many detect head '
            'is available (Detect.fuse() removed both); pin an ultralytics '
            'release that preserves the deployment head')
    for i in range(self.nl):
        scores = cls_layers[i](x[i]).permute(0, 2, 3, 1)
        bboxes = box_layers[i](x[i]).permute(0, 2, 3, 1)
        res.append(scores)
        res.append(bboxes)
    return res

def export_bpu_onnx(model_path: str, output_name: str='yolo26_bpu.onnx', imgsz: int=640, opset=11, simplify=False):
    """Export YOLO26 model to BPU-friendly ONNX."""
    global torch, YOLO, Detect
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.modules import Detect
    print(f'Loading model: {model_path}...')
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f'Error loading model: {e}')
        raise RuntimeError('YOLO26 export failed; see preceding error')
    print('Applying BPU Monkey Patch (Output Layout: NHWC)...')
    Detect.forward = bpu_detect_forward
    print(f'Starting export (imgsz={imgsz})...')
    try:
        # Keep one-to-one weights before Ultralytics fuses away the unused head.
        exported_path = model.export(format='onnx', imgsz=imgsz, dynamic=False, opset=opset, simplify=simplify, nms=False)
    except Exception as e:
        print(f'Export exception: {e}')
        raise RuntimeError('YOLO26 export failed; see preceding error')
    if exported_path:
        adapt_calibration_batch8(exported_path, "detect")
        if output_name and exported_path != output_name:
            out_dir = os.path.dirname(output_name)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            shutil.move(exported_path, output_name)
            print(f'Renamed output to: {output_name}')
            return output_name
        return exported_path
    else:
        raise RuntimeError('Exporter returned no ONNX artifact')
        return None
if __name__ == '__main__':
    main()
