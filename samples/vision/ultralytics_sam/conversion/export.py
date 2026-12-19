# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export a pinned SAM checkpoint as separate image and single-box ONNX graphs."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_sam.runtime.python.prompts import normalized, prepare, prompt, select


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_weights(path):
    pins = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
    if path.name not in pins or sha(path) != pins[path.name]:
        raise ValueError("Expected a supported checkpoint with the published SHA-256")
    return pins[path.name]


def export(weights, image, box, opset, output):
    import torch
    import onnxruntime as ort
    import ultralytics
    from ultralytics.models.sam.build import build_sam
    from ultralytics.models.sam.predict import Predictor, SAM2Predictor
    from samples.vision.ultralytics_sam.conversion.modules import Encoder, Decoder, trace_encoder

    digest = check_weights(weights)
    if output.exists() or opset not in (11, 17):
        raise ValueError("Use an unused directory and opset 11 or 17")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    frame = cv2.imread(str(image))
    if frame is None:
        raise ValueError("Cannot read the test image")
    tensor = torch.from_numpy(normalized(prepare(frame)))
    boxes = [torch.from_numpy(prompt(box, frame.shape)),
             torch.from_numpy(prompt([0, 0, frame.shape[1], frame.shape[0]], frame.shape))]
    sam2 = weights.name.startswith("sam2")
    model = build_sam(str(weights)).float().eval()
    ctx = SimpleNamespace(model=model, _bb_feat_sizes=[(256, 256), (128, 128), (64, 64)])
    names = ["embedding", "high_4", "high_8"] if sam2 else ["embedding"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        encoder, decoder = Encoder(model, sam2).eval(), Decoder(model, sam2).eval()
        features = encoder(tensor)
        if sam2:
            original = SAM2Predictor.get_im_features(ctx, tensor)
            references = [original["image_embed"], *original["high_res_feats"]]
        else:
            original = Predictor.get_im_features(ctx, tensor)
            references = [original]
        for actual, expected in zip(features, references, strict=True):
            torch.testing.assert_close(actual, expected)
        enc, dec = Path(tmp) / "encoder.onnx", Path(tmp) / "decoder.onnx"
        torch.onnx.export(decoder, (boxes[0], *features), str(dec), opset_version=opset,
                          input_names=["box", *names], output_names=["masks", "scores"], dynamo=False)
        trace_encoder(encoder, tensor, enc, names, opset)
        runtime = ort.InferenceSession(str(enc), options, providers=["CPUExecutionProvider"])
        values = runtime.run(names, {"image": tensor.numpy()})
        del runtime
        errors = {}
        for name, value, expected in zip(names, values, references, strict=True):
            np.testing.assert_allclose(value, expected.numpy(), atol=0.003, rtol=0.001)
            errors[name] = float(np.max(np.abs(value - expected.numpy())))
        runtime = ort.InferenceSession(str(dec), options, providers=["CPUExecutionProvider"])
        checks = []
        for coords in boxes:
            if sam2:
                mask, score = SAM2Predictor._inference_features(
                    ctx, original, points=coords.view(1, 2, 2), labels=torch.tensor([[2, 3]], dtype=torch.int32))
            else:
                mask, score = Predictor._inference_features(ctx, original, bboxes=coords)
            expected = decoder(coords, *features)
            single, quality, index = select(*(t.numpy() for t in expected), sam2)
            np.testing.assert_allclose(single, mask[0].numpy(), atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(quality, score.item(), atol=1e-5)
            raw = runtime.run(["masks", "scores"], dict(zip(["box", *names], [coords.numpy(), *values])))
            logits, confidence, selected = select(*raw, sam2)
            if selected != index:
                raise ValueError("Different mask selection")
            np.testing.assert_allclose(raw[0], expected[0].numpy(), atol=0.015, rtol=0.002)
            np.testing.assert_allclose(raw[1], expected[1].numpy(), atol=0.001, rtol=0.001)
            union = np.count_nonzero((single > 0) | (logits > 0))
            changed = int(np.count_nonzero((single > 0) != (logits > 0)))
            if changed > 0.005 * union:
                raise ValueError("Binary mask IoU below 0.995")
            checks.append(dict(box=coords.tolist(), selected=selected, quality=confidence,
                               changed_pixels=changed, union_pixels=int(union),
                               max_mask_error=float(np.max(np.abs(logits - single)))))
        manifest = dict(variant=weights.stem, sam2=sam2, opset=opset, checkpoint_sha256=digest,
                        image_sha256=sha(image), ultralytics=ultralytics.__version__, torch=str(torch.__version__),
                        encoder_sha256=sha(enc), decoder_sha256=sha(dec), features=names,
                        max_abs_error=errors, checks=checks)
        (Path(tmp) / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
        Path(tmp).rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "image", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--box", type=float, nargs=4, required=True)
    parser.add_argument("--opset", type=int, choices=[11, 17], required=True)
    export(**vars(parser.parse_args()))
