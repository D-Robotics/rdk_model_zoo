English | [简体中文](README_cn.md)

# RTMPose artifacts

<a id="artifacts"></a>
## Model files

Choose one model per board and variant. Download S100, S100P or S600 HBM files with `download.sh`. For X5, [compile a BIN locally](../conversion/README.md).

| Target | march | opset | NV12 | Source | File |
| --- | --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | manual (local build) | `rtmpose_<id>_x5.bin` |
| s100 | nash-e | 17 | Y + UV | download | `rtmpose_<id>_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | download | `rtmpose_<id>_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | download | `rtmpose_<id>_s600.hbm` |

| Variant | id | H × W | simcc_x | simcc_y |
| --- | --- | --- | --- | --- |
| hand-21 | hand_21 | 256 × 256 | 1×21×512 | 1×21×512 |
| body-17 | body_17 | 256 × 192 | 1×17×384 | 1×17×512 |
| wholebody-133 | wholebody_133 | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="directory"></a>
## Directory

- `download.sh` launches `download.py` with the supplied options.
- `download.py` reads the [S-series manifest](../../../../docs/release/s/models.yaml) and checks SHA-256. If a local file has a different digest, choose a fresh output directory.

<a id="preparation"></a>
## Prepare a model

### S100 / S100P / S600

From the repository root on an S board, set `TARGET` to `s100`, `s100p` or `s600`. Use the same target and variant for download and inference.

```bash
export D="$HOME/rtmpose-work"
export TARGET=s100
python3 -m pip install PyYAML
bash samples/vision/rtmpose/model/download.sh --target "$TARGET" --variant body-17 --output-dir "$D/models"
export MODEL="$D/models/rtmpose_body_17_${TARGET}.hbm"
```

All three arguments are required. Choose `body-17`, `hand-21` or `wholebody-133`. Pass the downloaded HBM to either runtime with `--model-path`.

### X5

From the repository root in the [export environment](../conversion/README.md#export), set `D` and export the model. If the download fails, pass the [pinned checkpoint](../conversion/weights.json) via `--weights FILE`.

```bash
export D="$HOME/rtmpose-work"
mkdir -p "$D"
export PYTHONPATH="$PWD"
```

```bash
python3 -m samples.vision.rtmpose.conversion.export --target x5 --variant body-17 --output-dir "$D/export"
```

Prepare [single-person crops](../conversion/README.md#calibration) in `$D/people`. In X5 OE 1.2.8, mount the same workspace and repeat the environment settings above before compiling.

```bash
python3 -m samples.vision.rtmpose.conversion.compile --export-dir "$D/export" --images "$D/people" --output-dir "$D/build"
sha256sum "$D/build/compiled/rtmpose_body_17_x5.bin"
```

<a id="accompanying-files"></a>
## Companion files

Keep `manifest.json` with `model.onnx` for compilation. Board inference needs the compiled graph and image only.

<a id="local-paths"></a>
## Local paths

- **S100 / S100P / S600** — Use `$D/models/rtmpose_<id>_<target>.hbm`.
- **X5** — Copy `$D/build/compiled/` to the board and select the matching BIN.

Pass the full filename with `--model-path` for each run.

<a id="formats-checksums"></a>
## Checksums

Locally compiled X5 BIN files have no published digest (`sha256: null (unknown)`). Verify both ends of each transfer. The downloadable HBM files use the following hashes.

| HBM | SHA-256 |
| --- | --- |
| [rtmpose_body_17_s100.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100/rtmpose/rtmpose_body_17_s100.hbm) | `d6007cb0975037a5ed815a89f5492de659d1266c32338617ebbc58861aed48b7` |
| [rtmpose_hand_21_s100.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100/rtmpose/rtmpose_hand_21_s100.hbm) | `ed48a2b56b6f485824690370e3d64e15b97f7ea80041d23f69c9a8f260f53b13` |
| [rtmpose_wholebody_133_s100.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100/rtmpose/rtmpose_wholebody_133_s100.hbm) | `398809597b3ca0b1222b45b8dd92bbb6acb86bc278c2bf737707d74225262bbd` |
| [rtmpose_body_17_s100p.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100p/rtmpose/rtmpose_body_17_s100p.hbm) | `6b26fae063b3ab59cf6e16ac1f62925540088e8be5d1c35b0a8fc3f4a83f8eab` |
| [rtmpose_hand_21_s100p.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100p/rtmpose/rtmpose_hand_21_s100p.hbm) | `dbfbd72c7d51f6e7e55e6f04d722b9f0ba63363e80b5aa1488db26e6cd261275` |
| [rtmpose_wholebody_133_s100p.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100p/rtmpose/rtmpose_wholebody_133_s100p.hbm) | `8d25e5c12635cd6f56908c30fc36c039bf0f6c4d50195912fd805d121274d83a` |
| [rtmpose_body_17_s600.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s600/rtmpose/rtmpose_body_17_s600.hbm) | `8e6733ab01008c22a2ea60e92fa7ab35cecd4aa95242606a64f67257fd97579c` |
| [rtmpose_hand_21_s600.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s600/rtmpose/rtmpose_hand_21_s600.hbm) | `06b10461d94f712439ee397aa87d8503cf2204fd82de69a9a577fe95bb0dc3f3` |
| [rtmpose_wholebody_133_s600.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s600/rtmpose/rtmpose_wholebody_133_s600.hbm) | `834cca8a008a7031e55c5c0e715c29b41dc55e8fcd36d2a7e578c67ebe8954da` |
