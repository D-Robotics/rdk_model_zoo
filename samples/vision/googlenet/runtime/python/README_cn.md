[English](README.md) | 简体中文

# GoogLeNet Python 运行

<a id="overview"></a>
## Python 推理

[`main.py`](main.py) 解析参数，创建 `GoogLeNetClassifier`，调用 `predict` 并展示结果。
[`classify.py`](classify.py) 包含模型初始化、前处理、推理和后处理；
[`cli.py`](cli.py) 集中管理命令行参数、发布模型选择和结果展示。
图片读取、标签校验和 SDK 会话复用 `utils/py_utils/`。

<a id="directory"></a>
## 目录结构

```text
python/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── classify.py  # 分类前处理、推理与后处理
├── cli.py  # 参数与结果展示
├── main.py  # 命令行入口
└── run.sh  # 运行示例
```

<a id="environment"></a>
## 环境

板端使用系统 Python、`hbm_runtime`、NumPy、OpenCV 和 PyYAML。开发机按[环境说明](../../README_cn.md#prerequisites)安装依赖后，可运行 `--list-models` 和 `--dry-run`。

<a id="usage"></a>
## 用法

以下命令均在仓库根目录执行。在开发机上列出已注册模型，查看 X5 默认配置。

```bash
python3 samples/vision/googlenet/runtime/python/main.py --list-models
python3 samples/vision/googlenet/runtime/python/main.py --dry-run --target x5
```

在 X5 上下载模型并运行示例。成功时程序打印五条预测结果，退出码为 0。

```bash
# 在仓库根目录运行
bash samples/vision/googlenet/model/download.sh x5 googlenet
python3 samples/vision/googlenet/runtime/python/main.py \
  --target x5 --variant googlenet \
  --test-img samples/vision/googlenet/test_data/indigo_bunting.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names
```

下载完成后，无参数命令会自动识别板卡。`run.sh` 可转发相同的参数。

```bash
# 在仓库根目录运行
python3 samples/vision/googlenet/runtime/python/main.py
```

S100 模型请先按[模型准备](../../model/README_cn.md#preparation)下载，再在开发机上检查模型配置。

```bash
python3 samples/vision/googlenet/runtime/python/main.py --target s100 --variant torchvision-021-crop224-int16-o1-20261103 --dry-run
```

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | choice | auto | auto/x5/s100/s100p/s600；必须匹配实际板卡，发布支持范围见根支持矩阵 |
| `--asset-id` | string | null | 精确的发布清单制品引用 |
| `--variant` | choice | null | X5 默认使用 `googlenet`，用 `--list-models` 查看各板卡的变体名。 |
| `--model-path` | string | null | 本地模型路径。覆盖默认路径时须同时指定 `--asset-id`。 |
| `--test-img` | string | samples/vision/googlenet/test_data/indigo_bunting.JPEG | BGR 图像路径 |
| `--label-file` | string | datasets/imagenet/imagenet_classes.names | ImageNet 标签，每行一项 |
| `--top-k` | int | 5 | 输出结果数 |
| `--topk` | int | 5 | top-k 的别名 |
| `--resize-type` | int | null | `0` 直接缩放，`1` 等比缩放并填充。省略时按模型配置处理。 |
| `--priority` | int | 0 | 运行调度优先级 0–255 |
| `--bpu-cores` | int list | [0] | 运行使用的 BPU 核编号 |
| `--img-save-path` | string | null | 可选标注输出路径 |
| `--list-models` | flag | false | 只列出发布制品，不加载 SDK |
| `--dry-run` | flag | false | 仅解析契约，不加载模型或 SDK |

<a id="results"></a>
## 结果

`ClassificationResult` 包含 int64 类别 ID、float32 softmax 分数和标签元组。命令行按分数从高到低打印前 K 名，同分时按类别 ID 升序排列。使用 `--img-save-path` 保存标注图。

<a id="integration-example"></a>
## 集成示例

在仓库根目录运行示例，先用下载脚本准备模型。本例省略可选标签，
因此标签值为类别 ID 字符串。

```python
from samples.vision.googlenet.runtime.python.classify import GoogLeNetClassifier
from samples.vision.googlenet.runtime.python.cli import resolve_selection

selection = resolve_selection("x5", variant="googlenet")
contract = selection.contract
model = GoogLeNetClassifier(
    selection.model_path, target=selection.target,
    input_size=(contract.input_height, contract.input_width),
    class_count=contract.class_count, top_k=5,
    resize_type=contract.resize_type,
    resize_interpolation=contract.resize_interpolation,
    score_policy=contract.output_score_policy,
    output_transform=contract.output_transform,
)
result = model.predict("samples/vision/googlenet/test_data/indigo_bunting.JPEG")
print(result.class_ids, result.scores, result.labels)
```

`predict` 接受本地图像路径或 BGR `uint8` 数组，不会原地修改数组。

<a id="stage-io"></a>
## 阶段输入输出

| 阶段 | 输入 | 输出 |
| --- | --- | --- |
| `preprocess` | 图片路径或 BGR uint8 H×W×3 数组 | `PreparedInput`，含 NV12 张量和缩放信息 |
| `infer` | `PreparedInput` | 按名称索引的原始输出张量 |
| `postprocess` | 去除单维度后形状为 `(1000,)` 的 float32 分类分数 | 经 softmax 和稳定排序得到的 Top-K `ClassificationResult` |
| `predict` | 图片路径或 BGR 数组 | 串联上述三个阶段的结果 |

- X5 使用打包的 uint8 NV12 张量（75264 字节）。`googlenet` 使用线性插值等比缩放，边缘填充 BGR 127。
- S 系列模型分别接收 uint8 类型的 Y `[1,224,224,1]` 和 UV `[1,112,112,2]` 张量。
- TorchVision 的预处理配置（模式 2）使用 Pillow 双三次插值将短边缩放到 256，再将中心偏移量取整，裁出 224×224 图像。

<a id="troubleshooting"></a>
## 排障

- 找不到文件时，请按[模型准备](../../model/README_cn.md#preparation)下载对应板卡的模型。指定外部路径时需提供完整的 `--asset-id`。
- 张量形状或类型不匹配时，核对板卡、变体和模型元数据是否与上表一致。
- S 系列可用 `--dry-run` 检查配置。`GoogLeNetClassifier` 创建运行器时未传入 `resize_shorter=256`，导致模式 2 在加载模型前报缩放尺寸错误。请使用 X5 示例进行推理。
