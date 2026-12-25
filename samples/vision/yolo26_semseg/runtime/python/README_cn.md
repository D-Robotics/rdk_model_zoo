[English](README.md) | 简体中文

# YOLO26 SemSeg · Python

<a id="overview"></a>
## Python 推理

执行 NV12 推理并将类别图映射回原图。

<a id="directory"></a>
## 目录结构

run.sh 调用 main.py，cli.py 选择制品，semseg.py 实现推理阶段。

<a id="environment"></a>
## 环境

使用 Python 3.10+、NumPy 和 OpenCV 4.x。板端推理需要匹配的 RDK 系统镜像和 hbm_runtime。

<a id="usage"></a>
## 使用

请先将对应编译产物放到 `../../model/<target>/`（见[模型准备](../../model/README_cn.md)），再在本目录执行。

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
| `--list-models` | `false` | 列出手动安装路径 |
| `--dry-run` | `false` | 仅解析参数 |
| `--no-save` | `false` | 禁止写盘 |

`--target auto|x5|s100|s100p|s600` · `--variant n|s|m|l|x` · `--model-path PATH` · `--test-img PATH` · `--list-models` · `--dry-run` · `--no-save`

默认选择 auto、n 与 test_data/bus.jpg。主机检查时显式选择目标板。 --output 指定新目录，默认 result。

<a id="results"></a>
## 结果

canvas.png 为零基 ID 图，labels.png 为原图大小，overlay.png 是叠加预览。

<a id="integration-example"></a>
## 集成示例

在 X5 仓库根目录执行

```python
import cv2
from samples.vision.yolo26_semseg.runtime.python.semseg import YOLO26SemSeg
from samples.vision.yolo26_semseg.runtime.python.cli import model_path, ROOT

model = YOLO26SemSeg(model_path("x5", "n"), "x5")
try:
    image = cv2.imread(str(ROOT / "test_data/bus.jpg"))
    inputs, roi = model.preprocess(image)
    outputs = model.infer(inputs)
    result = model.postprocess(outputs, image, roi)
    print(result.canvas.shape)
finally:
    model.close()
```

<a id="stage-io"></a>
## 阶段契约

preprocess 向上取整并居中填充 114。infer 接收 X5 合并或 S 分离 NV12。postprocess 对 1×150×80×80 或 1×80×80×150 的 float32 或 SCALE 输出逐类线性插值，保留首个最大值。predict 串联三步。

<a id="troubleshooting"></a>
## 排查

绑定失败时核对目标板、NV12 和量化描述符。输出路径须为新目录。
