[English](README.md) | 简体中文

# YOLOv5

<a id="overview"></a>
## 算法与来源

YOLOv5 是单阶段 anchor 检测器：CSPDarknet backbone 加 FPN+PAN 特征融合，三个特征尺度（stride 8/16/32）的检测头输出 COCO 风格的框、置信度和类别。`n/s/m/l/x` 规格在速度与精度间取舍。源工程为 [ultralytics/yolov5](https://github.com/ultralytics/yolov5)；本示例保留 X5 与 S 两套不同的输入协议。

新增转换规格 `s-v2.0-native-20261102`、`n-v7.0-native-20261102` 使用独立文件名与精确清单身份。X5 默认 `n-v7.0`、S 默认 `x-672` 均不变。新模型为 640×640，几何为最近邻直接拉伸，三个 NHWC float32 raw head；S 的新 F32 输出不执行旧制品的反量化。新 S 规格仅绑定 Python，历史 C++ S32/672 实现不适用。板端性能、精度和执行状态继续待实测。

YOLOv5 v7.0 实例分割（n/s/m/l/x）在 anchor 检测器基础上增加 prototype 掩码分支，为每个实例输出二值掩码。Python 和 C++ 均提供四板 640×640 实例分割运行接口，制品需按官方 [v7.0 release](https://github.com/ultralytics/yolov5/releases/tag/v7.0) 手动转换准备。

<a id="directory"></a>
## 目录结构

```text
yolov5/
├── conversion/                   # 导出、校准、编译
│   ├── export_v7_seg.py          # 固定 v7.0 实例分割 ONNX 导出
│   ├── compile_v7_seg.py         # 四板实例分割编译
│   ├── recipes/                 # 检测模型编译配置
│   ├── licenses/                # 上游许可
│   ├── UPSTREAM_NOTICE.md
│   └── README.md / README_cn.md
├── evaluator/                    # 检测一致性与 COCO 实例分割 AP
│   ├── eval_v7_seg.py
│   ├── native/
│   └── README.md / README_cn.md
├── model/                        # 下载或手动准备制品
│   ├── download.py / download.sh / download_model.sh
│   └── README.md / README_cn.md
├── runtime/
│   ├── python/
│   │   ├── main.py / cli.py / run.sh
│   │   ├── detection.py / segmentation.py
│   │   └── README.md / README_cn.md
│   └── cpp/
│       ├── inc/ / src/           # 检测与实例分割模型类
│       ├── CMakeLists.txt / launcher.py / run.sh
│       └── README.md / README_cn.md
├── test_data/                    # JPEG 示例、COCO 类别名与参考图
│   └── README.md / README_cn.md
├── tests/                        # Python 契约及 C++ 主机测试
│   ├── cpp/
│   ├── test_v7_seg.py
│   ├── test_v7_conversion.py / test_v7_evaluator.py
│   └── test_readme_contract.py
└── README.md / README_cn.md
```

<a id="support-matrix"></a>
## 模型与板卡支持

| 目标 | 变体 | Python | C++ | 说明 |
|---|---|---|---|---|
| X5 | n-v7.0、s/m/l/x-v2.0、s/m/l/x-v7.0 | 支持 | 支持 | Python 覆盖历史九个变体；C++ 构建运行见 `runtime/cpp/` |
| S100 | x-672 | 支持 | 支持 | Python 使用 `kite.jpg`；C++ 见 `runtime/cpp/` |
| S100 | n-v7.0-native-20261102 / s-v2.0-native-20261102 | 已核对主机绑定 | 不支持 | 已转换；待板端实测；Python 640/F32 |
| S100P | n-v7.0-native-20261102-s100p-o1-20261103 / s-v2.0-native-20261102-s100p-o1-20261103 | 已核对主机绑定 | 不支持 | 已转换检测模型；待板端实测；Python 640/F32 |
| S600 | x-672 | 支持 | 支持 | Python 使用 `kite.jpg`；C++ 见 `runtime/cpp/` |
| S600 | n-v7.0-native-20261102 / s-v2.0-native-20261102 | 已核对主机绑定 | 不支持 | 已转换；待板端实测；Python 640/F32 |

Python 和 C++ 入口使用上表的目标制品。运行前准备所选变体与匹配板端 SDK；X5 使用 `bus.jpg`，S100/S600 的 672×672 模型使用 `kite.jpg`。数据集计分见[评估指南](evaluator/README_cn.md)。

Python X5 使用单个 packed NV12 输入且默认直接拉伸；S Python 使用拆分的 Y/UV 输入且默认 letterbox。C++ 有独立源默认值，详见 `runtime/cpp/`。

<a id="segment-support"></a>
### 实例分割（v7.0）

| 目标 | 规格 | Python | C++ | 制品与板端状态 |
|---|---|---|---|---|
| x5 | n-v7.0、s-v7.0、m-v7.0、l-v7.0、x-v7.0 | 已实现 | 已实现 | 可通过 `model/download.sh --task segment` 下载 `.bin` |
| s100 | n-v7.0、s-v7.0、m-v7.0、l-v7.0、x-v7.0 | 已实现 | 已实现 | 可通过 `model/download.sh --task segment` 下载 `.hbm` |
| s100p | n-v7.0、s-v7.0、m-v7.0、l-v7.0、x-v7.0 | 已实现 | 已实现 | 可通过 `model/download.sh --task segment` 下载 `.hbm` |
| s600 | n-v7.0、s-v7.0、m-v7.0、l-v7.0、x-v7.0 | 已实现 | 已实现 | 可通过 `model/download.sh --task segment` 下载 `.hbm` |

分割实现统一采用 640×640 letterbox。X5 输入为 packed NV12；S 系列为分离的 Y 和 UV 平面。可通过 `bash samples/vision/yolov5/model/download.sh --task segment --target <target> --variant <size>-v7.0` 直接从公网 OSS 下载并校验 SHA-256（详见[模型准备](model/README_cn.md#segment-preparation)），也可按[转换指南](conversion/README_cn.md#segment-v7)自行编译。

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

检测的 `--list-models` 只读清单，分割则列出手动准备路径；`--dry-run` 必须显式指定目标板卡，只输出协议，不加载 SDK 或模型。运行时和 `run.sh` 都不会下载或安装依赖。

<a id="segment-quickstart"></a>
## 实例分割快速体验

在仓库根目录按[转换指南](conversion/README_cn.md#segment-v7)导出并编译所选 v7.0 分割权重。按[模型准备](model/README_cn.md#segment-preparation)使用本地清单核验实际制品。以下为 X5 示例，先将 `artifact` 替换为核验过的 .bin 路径，最后一条命令在 X5 板端执行。

```bash
target=x5
size=n
extension=bin
# 替换为转换指南生成的编译制品路径。
artifact=/path/to/compiled/model.bin
mkdir -p "samples/vision/yolov5/model/$target"
cp "$artifact" "samples/vision/yolov5/model/$target/yolov5$size-seg.$extension"

bash samples/vision/yolov5/runtime/python/run.sh --task segment --target "$target" --variant "${size}-v7.0" --test-img samples/vision/yolov5/test_data/bus.jpg --img-save-path samples/vision/yolov5/test_data/result_seg_python.jpg
```

```bash
# 在匹配的板卡上构建和运行 C++
cmake -S samples/vision/yolov5/runtime/cpp -B "samples/vision/yolov5/runtime/cpp/build/$target" -DYOLOV5_TARGET="$target"
cmake --build "samples/vision/yolov5/runtime/cpp/build/$target" --parallel
bash samples/vision/yolov5/runtime/cpp/run.sh --task segment --target "$target" --variant "${size}-v7.0" --test-img samples/vision/yolov5/test_data/bus.jpg --label-file samples/vision/yolov5/test_data/coco_classes.names --output samples/vision/yolov5/test_data/result_seg_cpp.jpg
```

S100、S100P、S600 分别令 `target` 为 `s100`、`s100p`、`s600`，`extension=hbm`，并将 `artifact` 指向该板卡已核验的 .hbm 文件；s/m/l/x 权重对应将 `size` 改为同名字符。同一 Python 命令以及 C++ 构建/运行命令可在对应板卡上执行。无需板卡或模型文件即可查看四板运行计划：

```bash
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target x5 --variant n-v7.0 --dry-run
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target s100 --variant n-v7.0 --dry-run
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target s100p --variant n-v7.0 --dry-run
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target s600 --variant n-v7.0 --dry-run
```

两个运行命令成功退出码为 0。显式指定的输出图片包含叠加实例掩码和检测框；使用 `--no-save` 可跳过图像保存。

<a id="expected-results"></a>
## 预期结果

成功的 Python 检测运行打印 `boxes`、`scores`、`class_ids` 三个 JSON 数组，并保存带框图片。boxes 是原图 XYXY，scores 在 `[0,1]`，class IDs 是 COCO 类别编号。X5 逆变换后框会截断为整数；S 保留浮点坐标。无检测时形状为 `(0,4)`、`(0,)`、`(0,)`。检测数量由模型和输入决定。

实例分割返回原图 XYXY 边框、置信度、连续 COCO 类别索引（0–79）以及每个保留框对应的二值 ROI 掩码。Python CLI 在检测数组之外打印 `mask_shapes` 与 `mask_pixels`；两种运行示例将叠加图保存至 `test_data/result_seg_python.jpg` 和 `test_data/result_seg_cpp.jpg`。实例数量随输入和权重变化，默认上限为 100。这里不提供未经实测的分割精度或性能数字。

<a id="entry-points"></a>
## 入口索引

- [`model/README_cn.md`](./model/README_cn.md)：已发布检测制品、手动分割制品路径与校验值。
- [`runtime/python/README_cn.md`](./runtime/python/README_cn.md)：参数解析器、三阶段和目标张量契约。
- [`runtime/cpp/README_cn.md`](./runtime/cpp/README_cn.md)：C++ 检测与实例分割构建、运行说明。
- [`conversion/README_cn.md`](./conversion/README_cn.md)：X5 YAML 与源转换命令。
- [`evaluator/README_cn.md`](./evaluator/README_cn.md)：检测一致性及 COCO 实例分割边框/掩码 AP。
- [`test_data/README_cn.md`](./test_data/README_cn.md)：随仓输入图片、类别名来源及离线示例。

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

仓库脚本和源示例文档遵循 Apache-2.0。v7.0 上游源码遵循 GPL-3.0，参见[上游声明](conversion/UPSTREAM_NOTICE.md)与[许可](conversion/licenses/YOLOv5-GPL-3.0.txt)。上游 YOLOv5 工程及下载权重遵循各自许可和来源；历史清单中的 `sha256: null (unknown)` 不代表已认证的发布摘要；新增制品保留精确摘要及对应上游模型许可。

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

本轮新增的独立规格和显式命令见 [模型准备](model/README_cn.md)。板端精度与性能尚未实测。
