# Image inference

Use XYXY coordinates in the original image. The encoder runs once per image. Reuse BoxPipeline.encode output across independent decode calls. On a board install the RDK Python runtime and ONNX Runtime, then append --target s100 --compiled PATH_TO_HBM (substitute the matching target and binary). Quality is the decoder estimate. Use a new PNG path.

```bash
python samples/vision/ultralytics_sam/evaluator/check_box.py --model export --image "$COCO/val2017/000000000139.jpg" --box 7.03 167.76 156.35 262.63 --output mask.png
```

This check uses locally exported graphs. A release CLI and automatic downloads require verified model artifacts and manifest entries.
