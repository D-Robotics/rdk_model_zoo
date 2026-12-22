English | [简体中文](README_cn.md)

# RTMPose artifacts

<a id="artifacts"></a>
## Manual builds

Each combination is a single top-down graph. Build locally with [conversion](../conversion/README.md).

| Target | march | opset | NV12 | File |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `rtmpose_<id>_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `rtmpose_<id>_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `rtmpose_<id>_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `rtmpose_<id>_s600.hbm` |

| Variant | id | H × W | simcc_x | simcc_y |
| --- | --- | --- | --- | --- |
| hand-21 | hand_21 | 256 × 256 | 1×21×512 | 1×21×512 |
| body-17 | body_17 | 256 × 192 | 1×17×384 | 1×17×512 |
| wholebody-133 | wholebody_133 | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="directory"></a>
## Directory

The README pair describes local files. Keep graphs outside this directory.

<a id="preparation"></a>
## Prepare a model

From the repository root in the export environment set `D` as below. Prepare subject crops in `$D/people`, then run the second command block for compilation in X5 OE with the same environment variables. If downloading fails, supply the matching [pinned checkpoint](../conversion/weights.json) via `--weights FILE`.

```bash
export D="$HOME/rtmpose-work"
mkdir -p "$D"
export PYTHONPATH="$PWD"
```

```bash
python3 -m samples.vision.rtmpose.conversion.export --target x5 --variant body-17 --output-dir "$D/export"
```

```bash
python3 -m samples.vision.rtmpose.conversion.compile --export-dir "$D/export" --images "$D/people" --output-dir "$D/build"
sha256sum "$D/build/compiled/rtmpose_body_17_x5.bin"
```

<a id="accompanying-files"></a>
## Companion files

Keep `manifest.json` with `model.onnx` for compilation. Board inference needs the compiled graph and image only.

<a id="local-paths"></a>
## Local paths

Copy `$D/build/compiled/` to the board. Pass the exact file using `--model-path` every time.

<a id="formats-checksums"></a>
## Checksums

Local BIN/HBM builds have `sha256: null (unknown)` in the absence of a release record. Compare `sha256sum` at both ends. Export checks the full checkpoint hash before loading.
