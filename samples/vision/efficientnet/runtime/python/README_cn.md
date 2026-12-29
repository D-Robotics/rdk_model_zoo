[English](README.md) | 简体中文

# EfficientNet Python 运行时

<a id="overview"></a>
## Python 推理

[`main.py`](main.py) 解析参数，创建 `EfficientNetClassifier`，调用 `predict` 并展示结果。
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

推理时使用板端镜像的 Python 环境和 `hbm_runtime`。在仓库根目录安装 NumPy、OpenCV、PyYAML 和 Pillow 等依赖。

```bash
python3 -m pip install -r samples/vision/efficientnet/requirements-host.txt
```

<a id="usage"></a>
## 使用方法

以下命令均在仓库根目录执行。开发机上可使用 `--help`、`--list-models` 或 `--dry-run` 查看模型配置，无需板端 SDK。

```bash
python3 samples/vision/efficientnet/runtime/python/main.py --list-models --target auto
python3 samples/vision/efficientnet/runtime/python/main.py --target x5 --variant timm-b2-ra-in1k --dry-run
```

X5 默认使用 `b2`，S100 和 S600 默认使用 `lite0`。在 S100P 上，请用 `--variant` 指定对应的 `timm-` 版本。

在 X5 上[准备模型](../../model/README_cn.md#preparation)后运行默认示例。第二条推理命令显式指定相同的模型、图片和标签。

```bash
bash samples/vision/efficientnet/model/download.sh x5 b2
python3 samples/vision/efficientnet/runtime/python/main.py

python3 samples/vision/efficientnet/runtime/python/main.py \
  --target x5 \
  --asset-id x5:efficientnet:EfficientNet_B2_224x224_nv12.bin \
  --model-path samples/vision/efficientnet/model/EfficientNet_B2_224x224_nv12.bin \
  --test-img samples/vision/efficientnet/test_data/Scottish_deerhound.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names
```

以 S100 为例，下载和推理时使用同一个版本。本目录的 `run.sh` 也可将这些参数转交给 `main.py`。

```bash
python3 samples/vision/efficientnet/model/download.py --target s100 --variant timm-b2-ra-in1k-s-int16-o1-20261103
python3 samples/vision/efficientnet/runtime/python/main.py --target s100 --variant timm-b2-ra-in1k-s-int16-o1-20261103 \
  --test-img samples/vision/efficientnet/test_data/Scottish_deerhound.JPEG --top-k 3
```

S100 的 Lite1 模型使用 240×240 输入。

```bash
bash samples/vision/efficientnet/model/download.sh s100 lite1
python3 samples/vision/efficientnet/runtime/python/main.py --target s100 --variant lite1
```

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | choice | auto | 执行目标：`auto`、`x5`、`s100`、`s100p`、`s600`；执行目标必须与检测到的硬件一致 |
| `--asset-id` | string | null | Manifest 中的完整 `group:sample:filename` 引用 |
| `--variant` | choice | null | X5 默认使用 `b2`，S100 和 S600 默认使用 `lite0`。在 S100P 上，请用 `--variant` 指定对应的 `timm-` 版本。 |
| `--model-path` | string | null | 本地 `.bin` 或 `.hbm` 文件，默认使用 `model/` 下的对应文件。指定路径时需同时传入 `--asset-id`。 |
| `--test-img` | string | samples/vision/efficientnet/test_data/Scottish_deerhound.JPEG | BGR 输入图像 |
| `--label-file` | string | datasets/imagenet/imagenet_classes.names | 每行一个类别的 ImageNet 标签 |
| `--top-k` | int | 5 | 打印的结果数量 |
| `--topk` | int | 5 | `--top-k` 的兼容拼写 |
| `--resize-type` | int | null | 省略时使用模型的预处理方式。可指定 `0` 直接拉伸或 `1` 等比缩放并用 BGR 127 填充。 |
| `--priority` | int | 0 | 运行时调度优先级（0-255） |
| `--bpu-cores` | int 列表 | [0] | 运行时 BPU 核编号 |
| `--img-save-path` | string | null | 可选的标注结果图输出路径 |
| `--list-models` | flag | false | 无需板卡列出 Manifest 支持的引用 |
| `--dry-run` | flag | false | 不加载模型与 SDK 解析/检查一个选择 |

上表默认值即 [`cli.py`](cli.py) 中 `build_parser` 定义的值。

<a id="results"></a>
## 结果

运行成功时退出码为 0，终端按分数从高到低显示类别 ID、分数和标签。设置 `--img-save-path` 可保存标注图。

- `timm-*` 使用内部模式 2。请省略 `--resize-type`，让 Pillow 用双三次插值将短边缩放至 256 像素，再将偏移量四舍五入，居中裁剪出 224×224 的图像。
- 其余版本默认等比缩放后填充。X5 接收打包的 `uint8` NV12 数据，长度为 `H*W*3/2` 字节（224×224 时为 75,264 字节）。
- S100、S100P 和 S600 分别接收两个 `uint8` 张量，Y 为 `(1,H,W,1)`，UV 为 `(1,H/2,W/2,2)`。
- Lite0 的输入为 224×224（UV 为 112×112），Lite4 为 380×380（UV 为 190×190）。直接拉伸时，Lite 使用最近邻插值，X5 使用线性插值。

去除长度为 1 的维度后，`raw_f32` 输出的形状为 `(1000,)`。分类器先对 logits 应用 softmax，再选取前 K 个类别。整数输出需配置 `dequant` 和对应的量化参数。

<a id="integration-example"></a>
## 集成示例

在仓库根目录执行 `bash samples/vision/efficientnet/model/download.sh s100 lite1`，然后在对应板卡的同一目录运行以下示例。

```python
from samples.vision.efficientnet.runtime.python.classify import EfficientNetClassifier
from samples.vision.efficientnet.runtime.python.cli import default_labels, resolve_selection

selection = resolve_selection(
    "s100",
    asset_id="s:efficientnet:s100/efficientnet_lite1_240x240_nv12.hbm",
    model_path="samples/vision/efficientnet/model/s100/efficientnet_lite1_240x240_nv12.hbm",
)
contract = selection.contract
model = EfficientNetClassifier(
    selection.model_path, target=selection.target,
    input_size=(contract.input_height, contract.input_width),
    class_count=contract.class_count, top_k=5,
    labels=default_labels("datasets/imagenet/imagenet_classes.names"),
    resize_type=contract.resize_type,
    resize_interpolation=contract.resize_interpolation,
    resize_shorter=contract.resize_shorter,
    score_policy=contract.output_score_policy,
    output_transform=contract.output_transform,
)
result = model.predict("samples/vision/efficientnet/test_data/Scottish_deerhound.JPEG")
print(result.class_ids, result.scores, result.labels)
```

`predict` 接受本地图像路径或 BGR `uint8` NumPy 数组，不会原地修改
数组。三个阶段也可以显式驱动：`prepared = model.preprocess(source)`、
`outputs = model.infer(prepared)`、`result = model.postprocess(outputs)`
——`predict` 恰好串联这些步骤。

<a id="stage-io"></a>
## 阶段 I/O

| 阶段 | 输入 | 输出 |
| --- | --- | --- |
| `preprocess`（`pre_process`） | 图像路径或一张任意尺寸的 BGR `uint8` 数组 | `PreparedInput.tensors`（按变体几何成形的 NV12 张量）+ `PreparedInput.transform`（每次调用冻结的 resize 上下文） |
| `infer`（`forward`） | `PreparedInput` | SDK 原始输出字典，含 float32 logits，X5 为 `[1,1000,1,1]`，S 系列为 `[1,1000]` |
| `postprocess`（`post_process`） | 原始输出（无 context：分类不消费几何） | `ClassificationResult(class_ids, scores, labels)`，按声明的分数策略稳定降序 Top-K |
| `predict` | 图像路径或 BGR `uint8` 数组 | 串联三阶段，返回同一 `ClassificationResult` |

<a id="troubleshooting"></a>
## 故障排查

| 现象 | 检查 |
| --- | --- |
| `Cannot identify this board` | 按支持矩阵选择目标，并在匹配的板卡上运行推理。 |
| `model_path requires --asset-id` | 从 `--list-models` 复制完整限定引用；不要使用裸文件名。 |
| 输入形状或 dtype 不匹配 | 核对制品引用与运行时元数据；Lite1 要求 240×240 输入，请核对模型的实际尺寸。 |
| 输出与参考运行不同 | 先固定同一制品、图像、resize 模式、Top-K 并对比原始输出，再考虑分数语义。 |
