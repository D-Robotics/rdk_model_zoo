# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export pinned MMPose CSPNeXt and RTMCCHead without the prediction codec."""

import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import onnx
import onnxruntime as ort
import torch
from mmpose.models import RTMCCHead
from mmdet.models.backbones import CSPNeXt
from samples.vision.rtmpose.runtime.python.cli import MARCH, PROFILES
from utils.py_utils.assets import sha256_file


class SplitProjection(torch.nn.Module):
    """Keep each 7×7×384 convolution within the Bayes-e limit of 32767."""

    def __init__(self, layer):
        super().__init__()
        self.left = torch.nn.Conv2d(384, layer.out_channels, 7, padding=3)
        self.right = torch.nn.Conv2d(384, layer.out_channels, 7, padding=3, bias=False)
        self.left.weight.copy_(layer.weight[:, :384])
        self.right.weight.copy_(layer.weight[:, 384:])
        self.left.bias.copy_(layer.bias)

    def forward(self, features):
        # Partition the reduction dimension. Add the original bias exactly once.
        left, right = torch.split(features, 384, dim=1)
        return self.left(left) + self.right(right)


class Graph(torch.nn.Module):
    """Match the checkpoint architecture, retaining both raw SimCC heads."""

    def __init__(self, w, h, k):
        super().__init__()
        small = k == 17
        self.backbone = CSPNeXt(
            deepen_factor=0.33 if small else 0.67,
            widen_factor=0.5 if small else 0.75,
            out_indices=(4,),
            norm_cfg=dict(type="BN", eps=1e-5),
            channel_attention=True,
            act_cfg=dict(type="SiLU"),
        )
        self.head = RTMCCHead(
            512 if small else 768,
            k,
            (w, h),
            (w // 32, h // 32),
            final_layer_kernel_size=7,
            gau_cfg=dict(
                hidden_dims=256,
                s=128,
                expansion_factor=2,
                dropout_rate=0.0,
                drop_path=0.0,
                act_fn="SiLU",
                use_rel_bias=False,
                pos_enc=False,
            ),
        )

    def forward(self, image):
        return self.head(self.backbone(image))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=MARCH, required=True)
    p.add_argument("--variant", choices=PROFILES, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = json.loads(Path(__file__).with_name("weights.json").read_text())[a.variant]
    weights = a.weights or out / Path(source["url"]).name
    if not a.weights and not weights.exists():
        urlretrieve(source["url"], weights)
    if sha256_file(weights) != source["sha256"]:
        raise ValueError("Checkpoint SHA-256 mismatch")
    w, h, k = PROFILES[a.variant]
    model = Graph(w, h, k).eval()
    model.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=False)["state_dict"],
        strict=True,
    )
    opset = 11 if a.target == "x5" else 17
    path = out / "model.onnx"
    names = ["simcc_x", "simcc_y"]
    torch.manual_seed(123)
    sample = torch.randn(1, 3, h, w)
    fixtures = [sample, torch.zeros_like(sample), torch.randn_like(sample)]
    references = [model(x) for x in fixtures]
    split_projection = a.target == "x5" and k != 17
    if split_projection:
        model.head.final_layer = SplitProjection(model.head.final_layer).eval()
    torch.onnx.export(
        model,
        sample,
        str(path),
        opset_version=opset,
        input_names=["image"],
        output_names=names,
    )
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    if any(n.op_type in ("ArgMax", "Softmax") for n in graph.graph.node):
        raise ValueError("Unexpected decode in graph")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    if [o.shape for o in session.get_outputs()] != [[1, k, 2 * w], [1, k, 2 * h]]:
        raise ValueError("Unexpected output shape")
    errors = []
    for x, reference in zip(fixtures, references):
        for ref, got in zip(reference, session.run(names, {"image": x.numpy()})):
            np.testing.assert_allclose(
                got, ref.numpy(), atol=1e-4, rtol=1e-3, equal_nan=False
            )
            errors.append(float(np.max(abs(got - ref.numpy()))))
    manifest = dict(
        target=a.target,
        variant=a.variant,
        weights=source,
        split_projection=split_projection,
        exporter_sha256=sha256_file(Path(__file__)),
        opset=opset,
        onnx_sha256=sha256_file(path),
        outputs=names,
        torch=torch.__version__,
        ort=ort.__version__,
        max_abs_errors=errors,
        atol=1e-4,
        rtol=1e-3,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest)


if __name__ == "__main__":
    main()
