English | [简体中文](README_cn.md)

# Export and compilation

<a id="source-model"></a>
## Source models

`export.py` downloads the [MediaPipe v1 bundle](UPSTREAM_NOTICE.md) as `$O/hand.task`. It verifies SHA-256 for the archive and both float16 TFLite files before exporting the palm detector and landmark regressor.

<a id="directory"></a>
## Files

- `export.py` exports static FP32 ONNX graphs.
- `prepare.py` writes calibration tensors and per-target YAML files.
- `x5_palm.py` splits and checks X5 palm PReLU slopes.
- `UPSTREAM_NOTICE.md` lists source hashes and license terms.

<a id="toolchain-targets"></a>
## OpenExplorer targets

| Target | OE / march | Palm | Landmark | Runtime |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="export"></a>
## Static ONNX

Use a Python 3.11 virtual environment on the host. Run from the repository root.

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
python3 -m pip install numpy==1.26.4 onnx==1.16.2 onnxruntime==1.19.2 tflite==2.18.0 tflite-runtime==2.14.0 opencv-python-headless==4.10.0.84 PyYAML
python3 -m samples.vision.hand_landmark.conversion.export --output-dir "$O"
```

- Both opsets take float32 RGB NCHW in [0,1]. The exporter folds dequantization, fixes convolution padding and replaces channel Pad with Concat.
- Detector postprocessing runs on the CPU. The export omits the world-coordinate head.
- Each graph must match TFLite on two seeded inputs with `atol=0.001` and `rtol=0.0001`. See `manifest.json` for per-head errors and hashes.

### X5 palm PReLU quantization

Mapper 1.24.3 can flip the sign of negative PReLU coefficients whose magnitude exceeds the largest positive slope. Use a separate directory for the opset 11 export.

| `--x5-palm` | Effect |
| --- | --- |
| `original` (default) | Keep the original graph. |
| `split` | Apply slope 4 then one quarter of the original slope on affected channels. Other channels start with slope 1. The floating-point function stays the same. |
| `split-dense` | Also replace four stride-two depthwise convolutions with equivalent diagonal kernels to reduce INT8 fallback. |

Prepare the [calibration folders](#calibration) first. Keep the landmark graph fixed when comparing the palm variants.

```bash
D="$O/x5-palm"
python3 -m samples.vision.hand_landmark.conversion.export --output-dir "$D" --x5-palm split-dense
python3 -m samples.vision.hand_landmark.conversion.prepare --target x5 --output-dir "$D" --scenes "$O/scenes" --crops "$O/crops" --palm-int16
```

Mount `$D` in the Mapper environment and run this command in its `x5/` subdirectory.

```bash
hb_mapper makertbin --model-type onnx -c palm.yaml
```

Back at the host repository root, check the quantized slope signs for each channel.

```bash
python3 -m samples.vision.hand_landmark.conversion.x5_palm --reference "$D/palm_11.onnx" --quantized "$D/x5/palm/palm_quantized_model.onnx"
```

<a id="calibration"></a>
## Calibration

Place full scenes in `$O/scenes` and upright square crops in `$O/crops`. The script uses every JPEG and PNG, with at least one file per folder. Aim for 100 or more representative images per stage and exclude evaluation images.

The released pair used 12 augmented views of one scene for Palm and two crops for Landmark. Changing calibration images changes the artifacts.

The following baseline uses the toolchain’s default precision. Set `T` to `x5`, `s100`, `s100p` or `s600`.

```bash
T=x5
python3 -m samples.vision.hand_landmark.conversion.prepare --output-dir "$O" --target "$T" --scenes "$O/scenes" --crops "$O/crops"
```

### Published configurations

Both stages use max calibration with RGB CHW float32. Both runtime adapters scale camera pixels by 1/255.

| Target | Export | Additional `prepare` flags | Calibration range |
| --- | --- | --- | --- |
| X5 | Opset 11 with `--x5-palm split-dense`, original Landmark | `--palm-int16` | [0,255] through the input adapter |
| S series | Original opset 17 | `--palm-int16 --landmark-int16` | [0,1] on the original graph |

### Calibration and precision options

Use a separate output directory per experiment. The public heads remain float32.

- `--palm-calibration kl` switches Palm alone to KL. Keep the landmark artifact fixed.
- `--palm-int16` requests INT16 for intermediate palm Conv, PRelu and Add outputs. The four SSD projections keep the compiler defaults.
- `--landmark-int16` requests INT16 for intermediate landmark features. The three output projections retain their defaults.
- `--coord-int16` targets only the `landmarks_conv` coordinate projection.

Both feature options require the ONNX Python package and can increase model size and latency. Inspect compiler logs and node types for INT8 fallback. With max calibration, swap only Palm and rerun full-pipeline and multi-hand evaluation.

<a id="compile"></a>
## Compile

Mount the output directory read/write in the matching OE environment. Set O to its mount path and T to the same target as above. Use X5 Mapper 1.24.3 (O2) or S horizon_tc_ui 3.5.3 (O0).

```bash
cd "$O/$T"
for stage in palm landmark; do
  if [ "$T" = x5 ]; then
    hb_mapper makertbin --model-type onnx -c "$stage.yaml" || exit 1
  else
    hb_compile -c "$stage.yaml" || exit 1
  fi
done
```

<a id="validation"></a>
## Inspect and run

In `$O/$T`, check for packed NV12 on X5 or split NV12 on S. Expect two float32 outputs for Palm and three for Landmark.

```bash
ext=hbm
if [ "$T" = x5 ]; then ext=bin; fi
for stage in palm landmark; do hrt_model_exec model_info --model_file "$stage/$stage.$ext"; done
```

Copy both files to the board and follow the [Python run command](../runtime/python/README.md#usage) with the compiled paths. Check `hands.json` for 21 points per detected hand.

<a id="artifacts"></a>
## Outputs

- X5 compiles `palm_11.onnx` and `landmark_11.onnx` into `.bin` files.
- S-series boards compile `palm_17.onnx` and `landmark_17.onnx` into `.hbm` files.

The [target table](#toolchain-targets) lists output paths relative to `$O`. Use a fresh output directory for each model pair.

<a id="known-gaps"></a>
## Deployment prerequisites

Use representative calibration data and [compare both stages](../evaluator/README.md) against the matching FP32 models on your target board.
