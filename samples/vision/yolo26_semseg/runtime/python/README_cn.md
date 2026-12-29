[English](README.md) | 简体中文

# YOLO26 SemSeg · Python

<a id="overview"></a>
## Python 推理

执行 NV12 推理并将类别图映射回原图。

<a id="directory"></a>
## 目录结构

```text
python/
├── run.sh                  # 将参数转交给 main.py
├── main.py                 # 加载模型并执行单图推理
├── cli.py                  # 解析参数、选择模型并保存 PNG 图像
└── semseg.py               # 准备 NV12 输入、执行推理并解码类别图
```

<a id="environment"></a>
## 环境

使用 Python 3.10+、PyYAML、NumPy 和 OpenCV 4.x。板端推理需要匹配的 RDK 系统镜像和 hbm_runtime。

<a id="usage"></a>
## 使用

在本目录执行。前两条命令可在开发机使用。后两条在 X5 上[下载模型](../../model/README_cn.md)并运行示例，`result` 应为新目录。

```bash
bash run.sh --help
bash run.sh --target x5 --dry-run
bash ../../model/download.sh --target x5
bash run.sh --target x5 --output result
```

<a id="parameters"></a>
## 参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--target` | `auto` | 目标板 |
| `--variant` | `n` | 模型档位 |
| `--model-path` | `null` | 本地制品路径 |
| `--test-img` | `samples/vision/yolo26_semseg/test_data/bus.jpg` | 输入图像 |
| `--output` | `result` | 新输出目录 |
| `--list-models` | `false` | 列出下载地址、校验值和路径 |
| `--dry-run` | `false` | 显示板卡和模型路径 |
| `--no-save` | `false` | 禁止写盘 |

`--target` 可选 `auto`、`x5`、`s100`、`s100p`、`s600`。`--variant` 可选 `n/s/m/l/x`。

板端运行 `bash run.sh` 会自动识别板卡，使用 `n` 模型和 `test_data/bus.jpg`。在主机上预览时请显式指定板卡。

<a id="results"></a>
## 结果

`canvas.png` 为 640×640 的类别图，含填充区。`labels.png` 按原图尺寸保存类别 ID 0–149。`overlay.png` 将类别颜色和原图等权叠加。

<a id="integration-example"></a>
## 集成示例

在 X5 的仓库根目录运行。示例先调用 `predict`，再分三步处理同一张图，便于查看中间结果。

```python
import cv2
from samples.vision.yolo26_semseg.runtime.python.semseg import YOLO26SemSeg
from samples.vision.yolo26_semseg.runtime.python.cli import model_path, ROOT

model = YOLO26SemSeg(model_path("x5", "n"), "x5")
try:
    image = cv2.imread(str(ROOT / "test_data/bus.jpg"))
    result = model.predict(image)
    print(result.labels.shape)

    inputs, roi = model.preprocess(image)
    outputs = model.infer(inputs)
    result = model.postprocess(outputs, image, roi)
    print(result.canvas.shape)
finally:
    model.close()
```

<a id="stage-io"></a>
## 阶段契约

- `preprocess` 将 `uint8` BGR 图像按比例缩放，尺寸向上取整，居中填充 114。X5 接收连续的 NV12 字节，S 系列分别接收 Y 和 UV 平面。
- `infer` 返回 1×150×80×80 或 1×80×80×150 的 `float32` 或 SCALE 量化得分。若需保留原始张量，在下次推理或关闭模型前复制。
- `postprocess` 先反量化，再逐类双线性上采样。并列时保留最小类别 ID，裁掉填充后用最近邻插值还原原图尺寸。

<a id="troubleshooting"></a>
## 排查

绑定失败时核对目标板、NV12 和量化描述符。输出路径须为新目录。
