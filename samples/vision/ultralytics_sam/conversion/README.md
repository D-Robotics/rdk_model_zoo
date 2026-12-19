# Export and calibrate

Check the source weight against checkpoints.json. Use one clean directory per target. X5 uses opset 11 and the x5 calibration folder. S100, S100P and S600 use 17 and the s folder. The exporter compares two boxes against native predictions. Keep the manifest and decoder with the compiled encoder. Use 32 or more training images in TRAIN. In the corresponding OE environment run hb_mapper makertbin for X5 or hb_compile for S series. Verify compiler placement and board accuracy before deployment.

```bash
src=samples/vision/ultralytics_sam/conversion
python "$src/export.py" --weights sam2.1_t.pt --image "$COCO/val2017/000000000139.jpg" --box 7.03 167.76 156.35 262.63 --opset 17 --output export
python "$src/calibrate.py" --source "$TRAIN" --output tensors
mkdir calibration
ln -s ../tensors/s calibration/image
python "$src/recipe.py" --platform s100 --export export > config.yaml
hb_compile --config config.yaml
```

## Interactive decoder geometry check

Run `python -m unittest samples.vision.ultralytics_sam.conversion.tests.test_interactive_decoder` from the repository root with the export dependencies and Ultralytics 8.4.153. The test compares the native mask head, the one-box wrapper and ONNX Runtime (opsets 11 and 17) using random features and initialized parameters. It checks SAM 2 at 1024 pixels with a 64 × 64 grid and the SAM 3 interactive architecture at 1008 with a 72 × 72 grid.

This check covers only the decoder interface. The release exporter and runtime still target the original 1024-pixel models. [SAM 3 and 3.1 checkpoints](https://docs.ultralytics.com/models/sam-3/) require separate access. Neither checkpoint has been evaluated here. Image encoding, concept prompts and video tracking remain unverified for those models.
