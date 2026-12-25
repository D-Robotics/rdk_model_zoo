[English](README.md) | 简体中文

# YOLOv5 模型制品

<a id="artifacts"></a>
## 制品清单

历史清单包含 9 个 X5 制品和 2 个 S 制品；本次新增制品见下方已转换表。下表的 `{size}` 只是表示 `s`、`m`、`l`、`x` 四种大小的文档简写，不能原样作为文件名。

| 目标板卡 | variant | filename | format | URL | SHA-256 |
|---|---|---|---|---|---|
| X5 | n-v7.0 | `yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | s-v2.0 | `yolov5s_tag_v2.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5s_tag_v2.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | m-v2.0 | `yolov5m_tag_v2.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5m_tag_v2.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | l-v2.0 | `yolov5l_tag_v2.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5l_tag_v2.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | x-v2.0 | `yolov5x_tag_v2.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5x_tag_v2.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | s-v7.0 | `yolov5s_tag_v7.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5s_tag_v7.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | m-v7.0 | `yolov5m_tag_v7.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5m_tag_v7.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | l-v7.0 | `yolov5l_tag_v7.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5l_tag_v7.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | x-v7.0 | `yolov5x_tag_v7.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5x_tag_v7.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| S100 | x-672 | `s100/yolov5x_672x672_nv12.hbm` | hbm | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_s100/ultralytics_YOLO/yolov5x_672x672_nv12.hbm` | null (unknown) |
| S600 | x-672 | `s600/yolov5x_672x672_nv12.hbm` | hbm | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_s600/ultralytics_YOLO/yolov5x_672x672_nv12.hbm` | null (unknown) |

S100P 已转换的检测规格见下方。上表历史制品的发布校验值仍为 `sha256: null (unknown)`；新增转换制品有精确摘要。

新增转换规格 `s-v2.0-native-20261102`、`n-v7.0-native-20261102` 使用独立文件名与精确清单身份。X5 默认 `n-v7.0`、S 默认 `x-672` 均不变。新模型为 640×640，几何为最近邻直接拉伸，三个 NHWC float32 raw head；S 的新 F32 输出不执行旧制品的反量化。新 S 规格仅绑定 Python，历史 C++ S32/672 实现不适用。板端性能、精度和执行状态继续待实测。

<a id="directory"></a>
## 目录结构

```text
model/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── download.py  # 准备模型文件
├── download.sh  # 模型准备命令
├── download_model.sh  # Shell 脚本
├── converted_assets.json  # 已转换检测制品身份
└── <target>/  # 手动准备的目标板卡分割制品
```

<a id="segment-artifacts"></a>
### v7.0 实例分割已发布制品

以下路径相对于 `model/` 目录。各规格为独立模型，包含三个 anchor head 和 mask prototype。

| Target | n-v7.0 | s-v7.0 | m-v7.0 | l-v7.0 | x-v7.0 |
|---|---|---|---|---|---|
| x5 | `x5/yolov5n-seg.bin` | `x5/yolov5s-seg.bin` | `x5/yolov5m-seg.bin` | `x5/yolov5l-seg.bin` | `x5/yolov5x-seg.bin` |
| s100 | `s100/yolov5n-seg.hbm` | `s100/yolov5s-seg.hbm` | `s100/yolov5m-seg.hbm` | `s100/yolov5l-seg.hbm` | `s100/yolov5x-seg.hbm` |
| s100p | `s100p/yolov5n-seg.hbm` | `s100p/yolov5s-seg.hbm` | `s100p/yolov5m-seg.hbm` | `s100p/yolov5l-seg.hbm` | `s100p/yolov5x-seg.hbm` |
| s600 | `s600/yolov5n-seg.hbm` | `s600/yolov5s-seg.hbm` | `s600/yolov5m-seg.hbm` | `s600/yolov5l-seg.hbm` | `s600/yolov5x-seg.hbm` |

全部 20 个组合均已上传公网 OSS 并在 `docs/release/{x5,s}/models.yaml` 记录精确 SHA-256，可通过 `download.sh --task segment` 直接下载校验，也可按[转换指南](../conversion/README_cn.md#segment-v7)使用官方 [YOLOv5 v7.0 权重](https://github.com/ultralytics/yolov5/releases/tag/v7.0)自行编译。

<a id="preparation"></a>
## 准备步骤

在允许显式联网的环境中从仓库根目录运行。使用下面显式 `--variant`/`--output-dir` 的写法，让制品落在已知路径：

```bash
python3 -m samples.vision.yolov5.model.download \
  --target x5 --variant n-v7.0 \
  --output-dir samples/vision/yolov5/model
```

S100/S600 使用 `--target s100 --variant x-672` 或 `--target s600 --variant x-672`。脚本会创建目标子目录，并打印观测 digest 和发布值（`unknown`），只下载所选清单行。`run.sh` 和运行时不会调用它。

<a id="segment-preparation"></a>
## 实例分割准备步骤

在仓库根目录直接下载并校验已发布的 v7.0 分割模型：

```bash
bash samples/vision/yolov5/model/download.sh --task segment --list-models
bash samples/vision/yolov5/model/download.sh --task segment --target x5 --variant n-v7.0
```

如需本地自行编译，可按[转换指南](../conversion/README_cn.md#segment-v7)准备工具链、固定上游版本、权重及校准输入，将不同板卡及规格编译到各自独立的输出目录。下面以 YOLOv5n X5 制品已编译到 `seg-n-x5/` 为例，按编译清单核验并复制生成制品：

```bash
target=x5
size=n
compiled=seg-n-x5
extension=bin
python3 - "$compiled" "$target" "$size" "$extension" <<'PYCODE'
import hashlib, json, shutil, sys
from pathlib import Path

output, target, size, extension = sys.argv[1:]
output = Path(output)
manifest = json.loads((output / "conversion-manifest.json").read_text())
artifact = output / manifest["artifact"]
if manifest["platform"] != target or artifact.suffix != "." + extension:
    raise ValueError(artifact)
digest = hashlib.sha256()
with artifact.open("rb") as source:
    for block in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(block)
if digest.hexdigest() != manifest["artifact_sha256"]:
    raise ValueError("Artifact SHA-256 mismatch")
destination = Path(f"samples/vision/yolov5/model/{target}/yolov5{size}-seg.{extension}")
destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(artifact, destination)
print(destination)
PYCODE
```

S100、S100P 或 S600 分别设置 `target=s100`、`target=s100p` 或 `target=s600`，`extension=hbm`，并将 `compiled` 改为对应编译输出目录。其他大小将 `size` 改为 s、m、l 或 x，并编译相匹配的上游权重。将原始编译报告、清单和本地制品摘要与制品一同保留。在仓库根目录查看或在对应板卡运行手动准备的模型：

```bash
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target "$target" --variant "${size}-v7.0" --dry-run
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target "$target" --variant "${size}-v7.0"
```

<a id="accompanying-files"></a>
## 伴随文件

- `../test_data/coco_classes.names`：仅用于可视化的 80 行 COCO 标签。
- `../test_data/bus.jpg`：X5 默认图；`../test_data/kite.jpg`：S 默认图。
- `conversion/` YAML：X5 源转换配置参考，不是模型二进制。

<a id="local-paths"></a>
## 本地路径

执行上述命令后，X5 文件位于 `samples/vision/yolov5/model/`；S 文件位于 `samples/vision/yolov5/model/s100/` 或 `model/s600/`。自定义检测模型 `--model-path` 需与精确匹配的 `--asset-id` 同时使用。分割的两种运行时默认路径为 X5 的 `model/<target>/yolov5<size>-seg.bin` 或 S 系列的 `model/<target>/yolov5<size>-seg.hbm`，也可通过 `--model-path` 指定手动准备的模型路径，无需 `--asset-id`。

<a id="formats-checksums"></a>
## 格式与校验值

历史 X5 制品为 640×640、Bayes-e、紧凑 NV12 的 `.bin`；历史 S100/S600 制品为 672×672 拆分 NV12 `.hbm`。上表历史制品的发布 SHA-256 为 `null`；新增 640×640 检测转换制品见已转换表，并登记精确摘要。分割 X5 使用 `.bin`，S 系列使用 `.hbm`，均为 640×640 NV12，并由 `download.sh --task segment` 按清单 SHA-256 校验（本地自编译时请保留 `conversion-manifest.json` 中的实际摘要）。

<a id="license"></a>
## 许可

仓库辅助脚本遵循 Apache-2.0。v7.0 上游源码遵循 GPL-3.0，参见[上游声明](../conversion/UPSTREAM_NOTICE.md)；模型来源和上游权重许可仍以 manifest/源发布为准。

<!-- completed-s-converted-20261102 -->
<a id="converted-s-artifacts"></a>
## 已完成转换的 S 制品

| 目标 | 规格 | 文件 | 板端 |
|---|---|---|---|
| S100 | `n-v7.0-native-20261102` | `s100/yolov5n_tag_v7.0_native_640x640_nashe_nv12_20261102.hbm` | not-run |
| S600 | `n-v7.0-native-20261102` | `s600/yolov5n_tag_v7.0_native_640x640_nashp_nv12_20261102.hbm` | not-run |
| S100 | `s-v2.0-native-20261102` | `s100/yolov5s_tag_v2.0_native_640x640_nashe_nv12_20261102.hbm` | not-run |
| S600 | `s-v2.0-native-20261102` | `s600/yolov5s_tag_v2.0_native_640x640_nashp_nv12_20261102.hbm` | not-run |

```bash
python3 -m samples.vision.yolov5.model.download --target s100 --variant n-v7.0-native-20261102
python3 -m samples.vision.yolov5.runtime.python.main --target s100 --variant n-v7.0-native-20261102 --dry-run
```

这些 640×640 规格使用拆分 UINT8 Y/UV 输入和三个 NHWC float32 raw head。已核对 Python 绑定和主机对照；板端推理、精度和性能均为 not-run。历史 672×672 C++ 绑定不适用。精确 URL、SHA-256 和模型许可见 `docs/release/s/models.yaml` 及公开 release 清单。
<!-- /completed-s-converted-20261102 -->

<!-- converted-all-20261103 -->

<a id="converted-s-profiles"></a>
## 本轮 S 系列转换规格（2026-11-03）

这些独立规格已完成转换、完整 OE 和实际 HBM 接口核验。源权重、ONNX、每目标配置、校准数量和摘要见 [converted_targets_20261103.json](../conversion/converted_targets_20261103.json)。

| 目标 | Native variant | 组件 | 校准图片 |
| --- | --- | --- | ---: |
| s100p | `n-v7.0-native-20261102-s100p-o1-20261103` | model | 200 |
| s100p | `s-v2.0-native-20261102-s100p-o1-20261103` | model | 200 |

```bash
python3 samples/vision/yolov5/model/download.py --target s100p --asset-id s:yolov5:s100p/yolov5n_tag_v7.0_native_640x640_nashm_nv12_20261103_o1.hbm
python3 samples/vision/yolov5/runtime/python/main.py --target s100p --variant n-v7.0-native-20261102-s100p-o1-20261103 --asset-id s:yolov5:s100p/yolov5n_tag_v7.0_native_640x640_nashm_nv12_20261103_o1.hbm --model-path /path/to/yolov5n_tag_v7.0_native_640x640_nashm_nv12_20261103_o1.hbm --test-img samples/vision/yolov5/test_data/kite.jpg
```

命令中的路径需要替换为实际文件。每套多组件模型须同时准备全部组件。旧默认与既有指标保留原身份；本轮规格的板端 smoke、数据集精度、Runtime 1/2 并发和 C++ 1/2 流均为 `not-run`。
