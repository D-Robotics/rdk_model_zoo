[English](README.md) | 简体中文

# YOLO26 ReID · Python

<a id="overview"></a>
## Python 推理

`Yolo26ReID` 从单张 BGR 行人裁剪图提取形状为 `(1, 512)` 的 float64 单位向量。X5、S100、S100P 和 S600 均支持 10 个变体。

<a id="directory"></a>
## 目录结构

```text
python/
├── run.sh   # 启动 main.py
├── main.py  # 读图、调用 predict 并输出特征
├── cli.py   # 解析参数与选择板端模型
└── reid.py  # NV12 预处理、推理与归一化
```

<a id="environment"></a>
## 环境

使用板端自带 `hbm_runtime` 的 Python 3.10+ 环境。若缺少 NumPy 或 OpenCV 4.x，可执行以下命令。

```bash
python3 -m pip install numpy 'opencv-python>=4,<5'
```

<a id="usage"></a>
## 使用方法

在 `samples/vision/yolo26_reid/runtime/python` 下查看可用参数和模型。以下命令也可在未安装板端 SDK 的主机运行。

```bash
bash run.sh --help
bash run.sh --list-models
bash run.sh --target x5 --dry-run
```

在 X5 上下载默认模型并运行。`run.sh` 会自动识别板卡，最后一条命令只打印特征。

```bash
bash ../../model/download.sh --target x5
bash run.sh
bash run.sh --target x5 --variant n --test-img ../../test_data/person.jpg --no-save
```

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | 可选 auto、x5、s100、s100p 或 s600 |
| `--variant` | str | `n` | 可选 n、s、m、l、x 或 n-market、s-market、m-market、l-market、x-market |
| `--model-path` | Path | `null` | 指定本地模型文件 |
| `--test-img` | Path | `samples/vision/yolo26_reid/test_data/person.jpg` | 输入 BGR 行人裁剪图 |
| `--output` | Path | `result` | 新建的输出目录。例如，`--output crops` 会生成 `crops/embedding.json`。 |
| `--list-models` | flag | `false` | 列出发布地址、摘要、大小与路径并退出 |
| `--dry-run` | flag | `false` | 仅解析并打印目标板与路径，不加载 SDK |
| `--no-save` | flag | `false` | 只打印结果 |
| `--resize-type` | int | `0` | 直接拉伸至 448×448（仅模式 0） |

`--list-models` 默认列出全部 40 个模型，指定板卡后列出对应的 10 个模型。每行包含下载地址、SHA-256、字节数和本地路径。

<a id="results"></a>
## 结果

运行成功时退出码为 0。首行显示板卡和模型路径，下一行是含 512 个数的 JSON 数组。`result/embedding.json` 保存同一数组并以换行符结尾。

用同一模型提取两张图的向量，点乘即可得到余弦相似度。各变体的[检索精度与吞吐](../../evaluator/README_cn.md#reference-results)见评测说明。

<a id="integration-example"></a>
## 集成示例

按上文下载 X5 的 `n` 模型后，在仓库根目录运行。示例先调用 `predict`，再逐步调用三个阶段。

```python
import cv2
import numpy as np
from samples.vision.yolo26_reid.runtime.python.cli import ROOT, model_path
from samples.vision.yolo26_reid.runtime.python.reid import Yolo26ReID

image = cv2.imread(str(ROOT / "test_data/person.jpg"))
model = Yolo26ReID(model_path("x5", "n"), "x5", resize_type=0)
try:
    embedding = model.predict(image)
    print(embedding.shape, embedding.dtype, np.linalg.norm(embedding))

    inputs = model.preprocess(image)
    outputs = model.infer(inputs)
    staged = model.postprocess(outputs)
    print(embedding[0] @ staged[0])
finally:
    model.close()
```

<a id="stage-io"></a>
## 三阶段输入输出

| 方法 | 输入 | 输出 |
| --- | --- | --- |
| `preprocess` | uint8 BGR `(H, W, 3)` | 双线性拉伸至 448×448，转为 uint8 NV12，返回 `{model_name: tensors}` |
| `infer` | 按名称绑定的 NV12 张量 | 同步执行 BPU 推理，复制输出并返回 `{model_name: {output_name: array}}` |
| `postprocess` | 包含原始特征的输出字典 | 整数先反量化，再用 float64 做 L2 归一化，返回 `(1, 512)` |

- **X5** 单个一维张量共 301,056 字节，先存 Y 再存交错 UV。张量名取自模型。
- **S 系列** 按 `y` 和 `uv` 或 `images_y` 和 `images_uv` 绑定，形状分别为 `(1, 448, 448, 1)` 和 `(1, 224, 224, 2)`。
- **输出** 单张量形状为 `(1, 512)`、`(1, 512, 1, 1)` 或 `(1, 1, 1, 512)`。支持 float32、int8、int16、int32，S 系列另支持 uint8。整数输出使用 1 或 512 个 `SCALE` 系数。

再次推理或调用 `close()` 后，`infer` 与 `predict` 返回的数组仍可使用。

<a id="troubleshooting"></a>
## 常见问题

- **找不到文件** 检查 `--test-img`，并为当前板卡重新[下载模型](../../model/README_cn.md#preparation)。
- **张量不匹配** 按上文检查 NV12 布局、特征维度和量化参数。
- **输出目录已存在** 用 `--output` 指定新目录，或加 `--no-save`。
