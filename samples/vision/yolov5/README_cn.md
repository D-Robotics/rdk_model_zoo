[English](README.md) | 简体中文

# YOLOv5

<a id="overview"></a>
## 算法与来源

YOLOv5 是单阶段 anchor 检测器：CSPDarknet backbone 加 FPN+PAN 特征融合，三个特征尺度（stride 8/16/32）的检测头输出 COCO 风格的框、置信度和类别。`n/s/m/l/x` 规格在速度与精度间取舍。源工程为 [ultralytics/yolov5](https://github.com/ultralytics/yolov5)；本示例保留 X5 与 S 两套不同的输入协议。

新增转换规格 `s-v2.0-native-20261102`、`n-v7.0-native-20261102` 使用独立文件名与精确清单身份。X5 默认 `n-v7.0`、S 默认 `x-672` 均不变。新模型为 640×640，几何为最近邻直接拉伸，三个 NHWC float32 raw head；S 的新 F32 输出不执行旧制品的反量化。新 S 规格仅绑定 Python，历史 C++ S32/672 实现不适用。板端性能、精度和执行状态继续待实测。

YOLOv5 v7.0 实例分割支持 n/s/m/l/x 的导出与评测。详情见[转换与评测说明](conversion/README_cn.md)。

<a id="directory"></a>
## 目录结构

```text
yolov5/
├── conversion/  # 导出与量化配置
├── evaluator/  # 评估程序与指标
├── model/  # 模型文件与下载脚本
├── runtime/  # 推理程序
├── test_data/  # 示例输入
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="support-matrix"></a>
## 模型与板卡支持

| 目标 | 变体 | Python | C++ | 说明 |
|---|---|---|---|---|
| X5 | n-v7.0、s/m/l/x-v2.0、s/m/l/x-v7.0 | 支持 | 支持 | Python 覆盖历史九个变体；C++ 构建运行见 `runtime/cpp/` |
| S100 | x-672 | 支持 | 支持 | Python 使用 `kite.jpg`；C++ 见 `runtime/cpp/` |
| S100 | n-v7.0-native-20261102 / s-v2.0-native-20261102 | 已核对主机绑定 | 不支持 | 已转换；板端 not-run；Python 640/F32 |
| S100P | — | 不支持 | 不支持 | 清单无 YOLOv5 制品；显式拒绝 |
| S600 | x-672 | 支持 | 支持 | Python 使用 `kite.jpg`；C++ 见 `runtime/cpp/` |
| S600 | n-v7.0-native-20261102 / s-v2.0-native-20261102 | 已核对主机绑定 | 不支持 | 已转换；板端 not-run；Python 640/F32 |

Python 和 C++ 入口使用上表的目标制品。运行前准备所选变体与匹配板端 SDK；X5 使用 `bus.jpg`，S100/S600 的 672×672 模型使用 `kite.jpg`。数据集计分见[评估指南](evaluator/README_cn.md)。

Python X5 使用单个 packed NV12 输入且默认直接拉伸；S Python 使用拆分的 Y/UV 输入且默认 letterbox。C++ 有独立源默认值，详见 `runtime/cpp/`。

<a id="prerequisites"></a>
## 环境前提

主机检查需要 Python 3、NumPy、OpenCV；清单工具还需要 PyYAML。板端推理需要匹配目标系统和 `hbm_runtime`；S 的跟踪/检测 CPU 后处理还需要 SciPy、`lap==0.5.12` 和 `cython-bbox==0.1.5`。转换需要对应 RDK OpenExplorer。历史制品的发布 SHA-256 仍未知；新增转换制品在 active 清单中记录精确摘要。

<a id="quickstart"></a>
## 快速体验

在仓库根目录显式准备制品，再运行 Python 检测器。下面使用 X5 `n-v7.0` 及其默认检查图片：

```bash
python3 -m samples.vision.yolov5.model.download \
  --target x5 --variant n-v7.0 \
  --output-dir samples/vision/yolov5/model
python3 -m samples.vision.yolov5.runtime.python.main \
  --target x5 --variant n-v7.0
```

第一条命令写入 `samples/vision/yolov5/model/yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin` 并打印观测 digest；发布 SHA-256 未知。第二条读取 `test_data/bus.jpg`，写入 `test_data/result_unified.jpg`，打印检测数组，成功退出码为 `0`。S100 可将两条命令改为 `--target s100 --variant x-672`；模型路径是 `model/s100/yolov5x_672x672_nv12.hbm`，默认图片是 `test_data/kite.jpg`。

`--list-models` 只读清单；`--dry-run` 必须显式指定目标板卡，只输出协议，不加载 SDK 或模型。运行时和 `run.sh` 都不会下载或安装依赖。

<a id="expected-results"></a>
## 预期结果

成功的 Python 运行打印 `boxes`、`scores`、`class_ids` 三个 JSON 数组，并保存带框图片。boxes 是原图 XYXY，scores 在 `[0,1]`，class IDs 是 COCO 类别编号。X5 逆变换后框会截断为整数；S 保留浮点坐标。无检测时形状为 `(0,4)`、`(0,)`、`(0,)`。检测数量由模型和输入决定。

<a id="entry-points"></a>
## 入口索引

- [`model/README_cn.md`](./model/README_cn.md)：X5/S 制品、URL、路径和校验值。
- [`runtime/python/README_cn.md`](./runtime/python/README_cn.md)：参数解析器、三阶段和目标张量契约。
- [`runtime/cpp/README_cn.md`](./runtime/cpp/README_cn.md)：现有 C++ 构建运行说明，包含编译依赖和运行参数。
- [`conversion/README_cn.md`](./conversion/README_cn.md)：X5 YAML 与源转换命令。
- [`evaluator/README_cn.md`](./evaluator/README_cn.md)：完整 raw 数组参考实现与当前实现对照。

<a id="historical-performance"></a>
## 参考性能

源 X5 参考数据表：

| 模型 | 尺寸 | 参数量 | BPU 吞吐 | Python 后处理 |
|---|---|---:|---:|---:|
| YOLOv5s_v2.0 | 640x640 | 7.5 M | 106.8 FPS | 12 ms |
| YOLOv5m_v2.0 | 640x640 | 21.8 M | 45.2 FPS | 12 ms |
| YOLOv5l_v2.0 | 640x640 | 47.8 M | 21.8 FPS | 12 ms |
| YOLOv5x_v2.0 | 640x640 | 89.0 M | 12.3 FPS | 12 ms |
| YOLOv5n_v7.0 | 640x640 | 1.9 M | 277.2 FPS | 12 ms |
| YOLOv5s_v7.0 | 640x640 | 7.2 M | 124.2 FPS | 12 ms |
| YOLOv5m_v7.0 | 640x640 | 21.2 M | 48.4 FPS | 12 ms |
| YOLOv5l_v7.0 | 640x640 | 46.5 M | 23.3 FPS | 12 ms |
| YOLOv5x_v7.0 | 640x640 | 86.7 M | 13.1 FPS | 12 ms |

<a id="license"></a>
## 许可

仓库脚本和源示例文档遵循 Apache-2.0。上游 YOLOv5 工程及下载权重遵循各自许可和来源；历史清单中的 `sha256: null (unknown)` 不代表已认证的发布摘要；新增制品保留精确摘要及对应上游模型许可。

<!-- completed-s-converted-20261102 -->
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

## 本轮 S 系列转换规格（2026-11-03）

本轮新增的独立规格和显式命令见 [模型准备](model/README_cn.md)。板端精度与性能尚未实测。
