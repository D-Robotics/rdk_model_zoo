English | [简体中文](README_cn.md)

# Export and compilation

<a id="source-model"></a>
## Source models

The [MediaPipe v1 archive](UPSTREAM_NOTICE.md) contains two float16 TFLite models. The exporter checks the archive and member SHA-256 values before conversion.

<a id="directory"></a>
## Files

`export.py` creates the FP32 graphs. `prepare.py` writes calibration tensors and matching YAML files. `x5_palm.py` applies and verifies the X5 PReLU slope split. `UPSTREAM_NOTICE.md` records upstream MediaPipe license and archive details.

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

Run from the repository root. For a host-only FP32 run, use Python 3.11 in a virtual environment.

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
python3 -m pip install numpy==1.26.4 onnx==1.16.2 onnxruntime==1.19.2 tflite==2.18.0 tflite-runtime==2.14.0 opencv-python-headless==4.10.0.84 PyYAML
python3 -m samples.vision.hand_landmark.conversion.export --output-dir "$O"
```

The exporter folds dequantization, uses fixed convolution pads and replaces channel Pad with Concat. Outputs exclude world coordinates and detector postprocessing. Both opsets use RGB float32 NCHW in [0,1]. Two seeded inputs per graph must satisfy atol=0.001, rtol=0.0001 against TFLite. See `manifest.json` for per-head errors and digests.

### X5 palm PReLU quantization

Export X5 opset 11 graphs to a separate directory. Mapper 1.24.3 can reverse the sign of negative PReLU coefficients whose magnitude exceeds the largest positive slope. Apply a positive slope of four followed by one quarter of the original coefficient on affected channels. The first slope is one elsewhere. This preserves the floating-point function. The `split-dense` profile also replaces four stride-two depthwise convolutions with equivalent diagonal kernels to reduce INT8 fallback. Select `split` to isolate the slope change. The default `original` keeps the original export behavior.

Reuse the scene and crop folders described below. Keep the landmark artifact fixed. Mount the new X5 directory in the Mapper environment and run the palm compile command from its x5 subdirectory.

```bash
D="$O/x5-palm"
python3 -m samples.vision.hand_landmark.conversion.export --output-dir "$D" --x5-palm split-dense
python3 -m samples.vision.hand_landmark.conversion.prepare --target x5 --output-dir "$D" --scenes "$O/scenes" --crops "$O/crops" --palm-int16
```

```bash
hb_mapper makertbin --model-type onnx -c palm.yaml
```

After compilation, check per-channel signs from the host repository root. This check complements paired on-board evaluation.

```bash
python3 -m samples.vision.hand_landmark.conversion.x5_palm --reference "$D/palm_11.onnx" --quantized "$D/x5/palm/palm_quantized_model.onnx"
```

<a id="calibration"></a>
## Calibration

Prepare two disjoint-from-evaluation image folders under `$O`. Put full scenes in `scenes` and upright square hand crops in `crops`. Use all JPEG/PNG files, at least one per folder. Aim for 100 or more representative images per stage. Select x5, s100, s100p or s600 as T.

For the published profiles, export X5 with `--x5-palm split-dense` and prepare with `--palm-int16` only. The X5 landmark graph is unchanged. For S use the original opset 17 export and prepare with `--palm-int16 --landmark-int16`. Both use max calibration. The baseline command below uses toolchain default precision. Different calibration images change the artifact.

```bash
T=x5
python3 -m samples.vision.hand_landmark.conversion.prepare --output-dir "$O" --target "$T" --scenes "$O/scenes" --crops "$O/crops"
```

The max calibrator reads RGB CHW float32. X5 calibrates through the input adapter and needs [0,255]. S calibrates the original graph and needs [0,1]. Both runtime adapters apply 1/255 to camera pixels. Append `--coord-int16` for a separate build to set only `landmarks_conv` output to INT16. The public heads remain float32.

Use a separate output directory and append `--palm-calibration kl` to use KL calibration only for the palm detector. Both stages default to max. Keep the landmark artifact fixed for comparison and exclude evaluation images from calibration.

In a separate build directory, use `--palm-int16` to request INT16 outputs for intermediate palm Conv, PRelu and Add nodes. The four SSD projections retain compiler defaults. Inspect compiler logs and node types for INT8 fallbacks. With default max calibration, swap only the palm artifact and retest the complete pipeline and multi-hand cases.

Add `--landmark-int16` to also request INT16 intermediate features in the landmark graph. Its three output projections keep their defaults unless `--coord-int16` explicitly selects the coordinate projection. Both feature options require the ONNX Python package and may increase model size and latency.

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

From the build directory check packed X5 or split S NV12 and two or three float outputs. Then follow the board command in the [Python guide](../runtime/python/README.md).

```bash
ext=hbm
if [ "$T" = x5 ]; then ext=bin; fi
for stage in palm landmark; do hrt_model_exec model_info --model_file "$stage/$stage.$ext"; done
```

<a id="artifacts"></a>
## Outputs

Download the default graph pairs from OSS or compile locally. Paths are relative to `$O`. The model pair uses 12 augmented views of one scene for Palm and two crops for Landmark. Use a fresh output directory when changing models. No public full-dataset accuracy claim is made. See the [paired evaluation protocol](../evaluator/README.md) before considering deployment.

X5 uses `palm_11.onnx` and `landmark_11.onnx`. S uses `palm_17.onnx` and `landmark_17.onnx`. Final paths are in the target table.

<a id="known-gaps"></a>
## Deployment prerequisites

Supply representative calibration data and evaluate both models on the intended board before deployment.
