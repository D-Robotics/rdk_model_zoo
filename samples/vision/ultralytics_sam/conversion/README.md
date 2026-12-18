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
