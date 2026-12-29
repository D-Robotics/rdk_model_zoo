[English](README.md) | 简体中文

# RTMPose 制品

<a id="artifacts"></a>
## 模型文件

按板卡和变体选择模型。S100、S100P 和 S600 通过 `download.sh` 下载 HBM，X5 需[本地编译 BIN](../conversion/README_cn.md)。

| Target | march | opset | NV12 | 来源 | File |
| --- | --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | 本地编译 | `rtmpose_<id>_x5.bin` |
| s100 | nash-e | 17 | Y + UV | OSS 下载 | `rtmpose_<id>_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | OSS 下载 | `rtmpose_<id>_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | OSS 下载 | `rtmpose_<id>_s600.hbm` |

| Variant | id | H × W | simcc_x | simcc_y |
| --- | --- | --- | --- | --- |
| hand-21 | hand_21 | 256 × 256 | 1×21×512 | 1×21×512 |
| body-17 | body_17 | 256 × 192 | 1×17×384 | 1×17×512 |
| wholebody-133 | wholebody_133 | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="directory"></a>
## 目录结构

- `download.sh` 将命令行参数传给 `download.py`。
- `download.py` 读取 [S 系列清单](../../../../docs/release/s/models.yaml)并核对 SHA-256。若已有文件的摘要不匹配，请换用新目录。

<a id="preparation"></a>
## 准备模型

### S100 / S100P / S600

在 S 系列板端的仓库根执行。将 `TARGET` 设为 `s100`、`s100p` 或 `s600`，下载与推理使用同一板型和变体。

```bash
export D="$HOME/rtmpose-work"
export TARGET=s100
python3 -m pip install PyYAML
bash samples/vision/rtmpose/model/download.sh --target "$TARGET" --variant body-17 --output-dir "$D/models"
export MODEL="$D/models/rtmpose_body_17_${TARGET}.hbm"
```

三个参数均为必填。可选 `body-17`、`hand-21` 或 `wholebody-133`。两个运行时都通过 `--model-path` 指定下载的 HBM。

### X5

在[导出环境](../conversion/README_cn.md#export)的仓库根目录设置 `D` 并导出模型。下载失败时通过 `--weights FILE` 指定[对应权重](../conversion/weights.json)。

```bash
export D="$HOME/rtmpose-work"
mkdir -p "$D"
export PYTHONPATH="$PWD"
```

```bash
python3 -m samples.vision.rtmpose.conversion.export --target x5 --variant body-17 --output-dir "$D/export"
```

在 `$D/people` 中放入[单人裁剪图](../conversion/README_cn.md#calibration)。在 X5 OE 1.2.8 中挂载同一目录，重新设置上述环境变量并编译。

```bash
python3 -m samples.vision.rtmpose.conversion.compile --export-dir "$D/export" --images "$D/people" --output-dir "$D/build"
sha256sum "$D/build/compiled/rtmpose_body_17_x5.bin"
```

<a id="accompanying-files"></a>
## 伴随文件

编译时 `manifest.json` 与 `model.onnx` 同目录。板端推理只需编译模型与图片。

<a id="local-paths"></a>
## 本地路径

- **S100 / S100P / S600**　使用 `$D/models/rtmpose_<id>_<target>.hbm`。
- **X5**　将 `$D/build/compiled/` 复制到板端，选择对应 BIN。

每次运行通过 `--model-path` 指定完整文件路径。

<a id="formats-checksums"></a>
## 校验值

本地编译的 X5 BIN 无统一发布摘要（`sha256: null (unknown)`），请在传输两端核对。可下载 HBM 的哈希如下。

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
