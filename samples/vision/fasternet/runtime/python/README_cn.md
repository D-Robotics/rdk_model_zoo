[English](README.md) | 简体中文

# FasterNet Python 运行时

<a id="overview"></a>
## Python 推理

[`main.py`](main.py) 解析参数，创建 `FasterNetClassifier`，调用 `predict` 并展示结果。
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

在 X5、S100、S100P 或 S600 上使用系统 Python 3、板端镜像自带的 `hbm_runtime`、NumPy、OpenCV 和 PyYAML。`timm-` 规格还需安装 Pillow。

在主机的虚拟环境中，从仓库根目录安装依赖。查看帮助、列出模型和预览配置均无需板端 SDK。

```bash
python3 -m pip install -r samples/vision/fasternet/requirements-host.txt
```

<a id="usage"></a>
## 使用方法

在仓库根目录执行。以下命令列出模型标识并预览所选配置，无需下载模型。

```bash
python3 samples/vision/fasternet/runtime/python/main.py --list-models
python3 samples/vision/fasternet/runtime/python/main.py --dry-run --target x5
```

在 X5 上下载默认模型 `s`，对 `drake.JPEG` 进行分类。

```bash
bash samples/vision/fasternet/model/download.sh x5 s
python3 samples/vision/fasternet/runtime/python/main.py
```

在 S100 上指定模型规格并保存标注图。使用 S100P 或 S600 时，同时修改两条命令的目标板卡。

```bash
python3 samples/vision/fasternet/model/download.py --target s100 --variant timm-s-in1k-s-int16-o1-20261103
python3 samples/vision/fasternet/runtime/python/main.py --target s100 --variant timm-s-in1k-s-int16-o1-20261103 \
  --test-img samples/vision/fasternet/test_data/drake.JPEG --img-save-path fasternet-result.jpg
```

`run.sh` 会把参数转交给 `main.py`。运行成功时默认打印前五项预测，退出码为 0。

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | choice | auto | 执行目标：`auto`、`x5`、`s100`、`s100p`、`s600`；执行目标必须与检测到的硬件一致 |
| `--asset-id` | string | null | Manifest 中的完整 `group:sample:filename` 引用 |
| `--variant` | choice | null | X5 默认使用 `s`。S 系列请从 `--list-models` 选择完整规格名。 |
| `--model-path` | string | null | 本地 `.bin` 或 `.hbm` 路径，须同时指定对应的 `--asset-id`。省略时使用默认下载路径。 |
| `--test-img` | string | samples/vision/fasternet/test_data/drake.JPEG | BGR 输入图像 |
| `--label-file` | string | datasets/imagenet/imagenet_classes.names | 每行一个类别的 ImageNet 标签 |
| `--top-k` | int | 5 | 打印的结果数量 |
| `--topk` | int | 5 | `--top-k` 的别名 |
| `--resize-type` | int | null | `0` 直接拉伸，`1` 等比缩放后填充。省略时按模型规格自动选择预处理方式。 |
| `--priority` | int | 0 | 运行时调度优先级（0-255） |
| `--bpu-cores` | int 列表 | [0] | 运行时 BPU 核编号 |
| `--img-save-path` | string | null | 可选的标注结果图输出路径 |
| `--list-models` | flag | false | 无需板卡列出 Manifest 支持的引用 |
| `--dry-run` | flag | false | 不加载模型与 SDK 解析/检查一个选择 |

上表默认值即 [`cli.py`](cli.py) 中 `build_parser` 定义的值。

<a id="results"></a>
## 结果

终端按分数从高到低打印类别 ID、标签和 softmax 分数。同分时 ID 较小的类别排在前面。指定 `--img-save-path` 才会保存标注图。

`ClassificationResult` 包含 `class_ids`（int64）、`scores`（float32）和 `labels`（字符串元组），各有 K 项。

<a id="integration-example"></a>
## 集成示例

按[模型准备](../../model/README_cn.md#preparation)下载 X5 默认模型，在 X5 的仓库根目录运行。示例未传入类别名列表，`labels` 返回类别 ID 字符串。

```python
from samples.vision.fasternet.runtime.python.classify import FasterNetClassifier
from samples.vision.fasternet.runtime.python.cli import resolve_selection

selection = resolve_selection(
    "x5",
    asset_id="x5:fasternet:FasterNet_S_224x224_nv12.bin",
    model_path="samples/vision/fasternet/model/FasterNet_S_224x224_nv12.bin",
)
contract = selection.contract
model = FasterNetClassifier(
    selection.model_path, target=selection.target,
    input_size=(contract.input_height, contract.input_width),
    class_count=contract.class_count, top_k=5,
    resize_type=contract.resize_type,
    resize_shorter=contract.resize_shorter,
    resize_interpolation=contract.resize_interpolation,
    score_policy=contract.output_score_policy,
    output_transform=contract.output_transform,
)
source = "samples/vision/fasternet/test_data/drake.JPEG"
result = model.predict(source)
print(result.class_ids, result.scores, result.labels)
```

如需查看中间张量，将上面的 `predict` 调用替换为以下三步。

```python
prepared = model.preprocess(source)
outputs = model.infer(prepared)
result = model.postprocess(outputs)
```

<a id="stage-io"></a>
## 阶段输入输出

| 阶段 | 输入 | 输出 |
| --- | --- | --- |
| `preprocess` | 图像路径或 BGR `uint8` 数组 `(H,W,3)` | `PreparedInput`，包含 NV12 张量和缩放参数 |
| `infer` | `PreparedInput` 或其张量字典 | 按输出名索引的原始 float32 分数，去除单维度后形状为 `(1000,)` |
| `postprocess` | 原始输出字典 | 包含前 K 个 softmax 分数的 `ClassificationResult` |

- X5 使用一个 75,264 字节的打包 `uint8` 张量。S 系列分别使用 Y `(1,224,224,1)` 和 UV `(1,112,112,2)`。
- 不带 `timm-` 前缀的 X5 规格默认用线性插值等比缩放，空白区域各通道填充 127。
- `timm-` 规格请省略 `--resize-type`，程序自动选择模式 2。Pillow 先用双三次插值将短边缩放到 256 像素，再将中心裁剪的起点四舍五入，裁出 224×224 图像。

<a id="troubleshooting"></a>
## 故障排查

- 找不到模型时，用 `--dry-run` 查看路径，再[下载对应文件](../../model/README_cn.md#preparation)。
- 使用 `--model-path` 时，从 `--list-models` 复制完整的 `--asset-id`。
- 板卡或张量不匹配时，对照[支持矩阵](../../README_cn.md#support-matrix)核对目标、文件格式和 NV12 布局。
