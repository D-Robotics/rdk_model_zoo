[English](README.md) | 简体中文

# RTMPose 制品

<a id="artifacts"></a>
## 手动制品

每个组合对应单阶段姿态图，使用[转换配方](../conversion/README_cn.md)自行编译。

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
## 目录

本目录的两份说明介绍本地制品，模型保存在目录外。

<a id="preparation"></a>
## 准备模型

在导出环境的仓库根设置 `D` 并导出。在 `$D/people` 放入目标裁剪图后，保留相同变量进入 X5 OE 执行编译块。下载失败时通过 `--weights FILE` 提供[锁定权重](../conversion/weights.json)。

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
## 伴随文件

编译时 `manifest.json` 与 `model.onnx` 同目录。板端推理只需编译模型与图片。

<a id="local-paths"></a>
## 本地路径

将 `$D/build/compiled/` 复制到板端，每次用 `--model-path` 指定文件。

<a id="formats-checksums"></a>
## 校验值

本地 BIN/HBM 没有发布记录，`sha256: null (unknown)`。传输两端用 `sha256sum` 比对。导出前核验完整权重哈希。
