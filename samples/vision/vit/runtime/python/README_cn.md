[English](README.md) | 简体中文

# ViT Python 运行

<a id="overview"></a>
## Python 推理

[`main.py`](main.py) 调用 [`classify.py`](classify.py) 中的 `ViTClassifier` 完成 CIFAR-10 分类，[`cli.py`](cli.py) 负责模型选择和结果展示。[`imagenet.py`](imagenet.py) 使用独立的预处理和 ImageNet-1k 标签运行 ViT-B/16。

<a id="directory"></a>
## 目录结构

```text
python/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── classify.py  # 分类前处理、推理与后处理
├── cli.py  # 参数与结果展示
├── imagenet.py  # ViT-B/16 特征图推理
├── main.py  # 命令行入口
└── run.sh  # 运行示例
```

<a id="environment"></a>
## 环境

需要完整仓库。S100 推理需要板端提供的 `hbm_runtime`；使用包含匹配 SDK 和 Python 环境的 S100 板端镜像。磁盘需容纳仓库、所选 HBM 和输出。只有重新转换需要 OE。

```bash
# 在仓库根目录运行
python3 -m venv .venv-vit
source .venv-vit/bin/activate
python3 -m pip install -r samples/vision/vit/requirements-host.txt
```

使用 ViT-B/16 时，在运行 `imagenet.py` 的 Python 环境中安装 Pillow。

```bash
python3 -m pip install "Pillow>=9.1"
```

<a id="usage"></a>
## 使用

### CIFAR-10

在 S100 上进入仓库根目录，准备 INT8 模型后任选一条推理命令。`run.sh` 的首个位置参数也可指定为 `int8` 或 `int16`。

```bash
bash samples/vision/vit/model/download.sh s100 int8
python3 samples/vision/vit/runtime/python/main.py
python3 samples/vision/vit/runtime/python/main.py --target s100 --variant int8 --test-img samples/vision/vit/test_data/airplane_0000.png --label-file samples/vision/vit/test_data/cifar10_classes.names --top-k 5
```

查看模型列表或解析配置：

```bash
python3 samples/vision/vit/runtime/python/main.py --list-models
python3 samples/vision/vit/runtime/python/main.py --dry-run --target s100 --variant int16
```

### ViT-B/16 · ImageNet-1k

在仓库根目录执行以下命令。`main.py --list-models` 只列出 CIFAR-10 模型。

```bash
python3 -m utils.py_utils.converted_featuremap --sample vit --target s100 \
  --variant tv-b16-imagenet1k-224-featuremap-int16-cpuptq-o1-20261105 \
  --asset-id s:vit:s100/vit_tv_b16_imagenet1k_224_featuremap_int16_cpuptq_o1_20261105_nashe.hbm
python3 -m samples.vision.vit.runtime.python.imagenet --target s100 \
  --test-img samples/vision/vit/test_data/banner_input_red_panda_20261105.png
```

<a id="parameters"></a>
## 参数

下表列出 CIFAR-10 入口 `main.py` 的参数。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | choice | auto | auto/x5/s100/s100p/s600；仅 s100 有制品 |
| `--asset-id` | str | None | 发布清单中的完整模型引用 |
| `--variant / --model-variant` | choice | None | int8/int16；解析后默认 int8 |
| `--model-path` | str | None | 外部路径需要 asset-id |
| `--test-img` | str | samples/vision/vit/test_data/airplane_0000.png | BGR 图像 |
| `--label-file` | str | samples/vision/vit/test_data/cifar10_classes.names | 字典或每行一个标签 |
| `--top-k / --topk` | int | 5 | 1..10 |
| `--resize-type` | choice | None | 0 最近邻直接缩放（默认），1 线性插值等比缩放并填充 |
| `--priority` | int | 0 | 0..255 |
| `--bpu-cores` | int list | [0] | 板端核心编号 |
| `--img-save-path` | str | None | 可选标注图片 |
| `--list-models` | flag | false | 不加载 SDK 或下载 |
| `--dry-run` | flag | false | 仅解析选择，不推理 |

图片/标签默认解析为当前仓库绝对路径。variant/resize 为 None 时使用所选模型配置的默认值。list/dry-run 互斥。

`imagenet.py` 必须指定 `--test-img`，默认使用 `--target s100`、`--backend board`、`--top-k 5`（范围 1–1000）及[已注册的 ViT-B/16 变体](../../model/README_cn.md#artifacts)。

使用 `--dry-run` 查看配置。在开发机上对照时，安装 ONNX Runtime，并用 `--backend source-onnx --source-onnx /path/to/model.onnx` 指定已登记的 ONNX 文件。

<a id="results"></a>
## 结果

- CIFAR-10 打印 `ClassificationResult` 中的类别 ID（0–9）、softmax 分数和标签。用 `--img-save-path` 保存标注图。
- ViT-B/16 输出 JSON，包含 `backend`、`target`、`asset_id` 和 `topk`。每条预测含 `class_id`、`label` 和 `probability`。

<a id="integration-example"></a>
## 集成示例

先在 S100 上下载 int8 模型，再运行以下示例。

```python
# 在 S100 上从仓库根目录运行，先准备 int8 模型
from pathlib import Path
from samples.vision.vit.runtime.python.classify import ViTClassifier
from samples.vision.vit.runtime.python.cli import resolve_selection
from utils.py_utils.labels import load_labels

selection = resolve_selection("s100", variant="int8")
labels = load_labels(Path("samples/vision/vit/test_data/cifar10_classes.names"))
contract = selection.contract
model = ViTClassifier(
    selection.model_path, target=selection.target,
    input_size=(contract.input_height, contract.input_width),
    class_count=contract.class_count, top_k=5, labels=labels,
    resize_type=contract.resize_type,
    resize_interpolation=contract.resize_interpolation,
    score_policy=contract.output_score_policy,
    output_transform=contract.output_transform,
)
model.set_scheduling_params(priority=0, bpu_cores=[0])
result = model.predict("samples/vision/vit/test_data/airplane_0000.png")
print(result.class_ids, result.scores, result.labels)
```

`predict` 接受本地图像路径或 BGR `uint8` 数组。阶段也可显式驱动
（`preprocess`/`infer`/`postprocess`）。

<a id="stage-io"></a>
## 三阶段 I/O

`ViTClassifier.predict` 按以下顺序处理 CIFAR-10 图片。

- `preprocess` 接收图片路径或 BGR uint8 数组。模式 0 使用最近邻缩放，模式 1 使用线性插值等比缩放并填充 127。
- `infer` 将 uint8 类型的 Y `[1,224,224,1]` 和 UV `[1,112,112,2]` 传给运行器，原样返回输出映射。
- `postprocess` 对十个 float32 分数执行 softmax，选出前 K 类。量化输出需要 `output_transform="dequant"` 和 SDK 量化元数据。

`imagenet.py` 使用 Pillow 双线性插值将短边缩放到 256，中心裁剪至 224×224 后归一化 RGB。模型输入为 float32 `images [1,3,224,224]`，输出为 float32 `logits [1,1000]`，再经 softmax 排序。

<a id="troubleshooting"></a>
## 排错

- 找不到 HBM 时，使用对应数据集的下载工具。指定外部 `--model-path` 时须提供完整的 `--asset-id`。
- 检查板卡是否为 S100，入口是否与输入格式和类别数匹配。CIFAR-10 的 `--top-k` 范围为 1–10。
