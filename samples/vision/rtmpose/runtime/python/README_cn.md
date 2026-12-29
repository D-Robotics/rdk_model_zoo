[English](README.md) | 简体中文

# RTMPose Python 接口

<a id="overview"></a>
## 概述

`RTMPose.predict` 每次处理一个手部、人体或全身框。命令行按输入顺序逐框推理，复用同一模型。

<a id="directory"></a>
## 目录结构

- `run.sh` 将参数传给 `main.py`，由后者加载和关闭模型。
- `cli.py` 解析目标框、打印 JSON 并绘制关键点。
- `pose.py` 实现三阶段推理和 `predict` 接口。

<a id="environment"></a>
## 环境

- **板端**　使用 Python 3.10、NumPy 1.23、OpenCV 4.6 和系统自带的 `hbm_runtime`。选择配有 X5 DNN 1.24.5 或 S 系列 UCP/DNN 3.13.6 的 RDK OS 镜像。
- **依赖**　缺少基础包时运行 `python3 -m pip install numpy opencv-python`。
- **主机**　列出模型和预览参数仅需标准库。实际推理需使用板端 SDK。

<a id="usage"></a>
## 运行

在仓库根目录运行，推理时必填 `--model-path` 和 `--image`。默认自动识别板卡，以整张图片为一个目标框。

- **X5**　[编译 BIN](../../conversion/README_cn.md) 并复制到下方路径。
- **S 系列**　[下载 HBM](../../model/README_cn.md) 并替换板卡和模型路径，例如 `s100` 和 `$D/models/rtmpose_body_17_s100.hbm`。

### 检查两个目标框（不推理）

```bash
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --dry-run --bbox '[[48,390,245,905],[221,400,345,860]]'
```

### 整图推理并打印结果

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --image datasets/coco/assets/bus.jpg --model-path "$MODEL" --no-save
```

### 绘制单人关键点

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | 自动识别或指定 x5、s100、s100p、s600 |
| `--variant` | str | `body-17` | body-17、hand-21、wholebody-133 |
| `--model-path` | path | `null` | 推理必填，编译模型文件 |
| `--image` | path | `null` | 推理必填，原图路径 |
| `--bbox` | str | `null` | 默认整图，可填 xyxy 逗号串、二维 JSON 数组或 .json 文件 |
| `--score-thres` | float | `0.3` | 仅绘制达到阈值的点，阈值范围 [0,1] |
| `--output-dir` | path | `outputs` | pose.png 输出目录 |
| `--no-save` | flag | `false` | 仅打印 |
| `--list-models` | flag | `false` | 列出支持的目标板与变体配置 |
| `--dry-run` | flag | `false` | 只检查参数 |

<a id="results"></a>
## 结果

推理成功时退出码为 0，终端按输入框顺序打印 JSON，每框一个 `K × 3` 数组。出错时返回非零退出码。

- **`x`、`y`** 为原图像素坐标，保留超出图像边界的值。
- **`score`** 为两轴原始峰值中的较小值，可能为负或大于 1。
- **`pose.png`** 用黄色标出达到 `--score-thres` 的点。绘制时取最近整数，半整数取偶数。阈值不影响 JSON 输出。

<a id="integration-example"></a>
## 集成示例

在 X5 仓库根使用上述文件运行，每个工作线程单独建立会话。

```python
import cv2
from pathlib import Path
from samples.vision.rtmpose.runtime.python.pose import RTMPose

path = Path.home() / 'rtmpose-work/build/compiled/rtmpose_body_17_x5.bin'
image = cv2.imread('datasets/coco/assets/bus.jpg')
roi = (48, 390, 245, 905)
model = RTMPose(path, 'x5', 'body-17')
try:
    print(model.predict(image, roi))
    inputs, geometry = model.preprocess(image, roi)
    outputs = model.infer(inputs)
    print(model.postprocess(outputs, geometry))
finally:
    model.close()
```

<a id="stage-io"></a>
## 阶段输入输出

1. **`preprocess`** 按模型宽高比调整目标框，绕中心扩展 1.25 倍。对 uint8 HWC BGR 图像做双线性采样，越界补黑，返回 NV12 数据和逆仿射参数。
   - **NV12 布局**　X5 将 Y 和 UV 顺序打包。S 系列分别输入 Y `(1,H,W,1)` 和 UV `(1,H/2,W/2,2)`。
2. **`infer`** 按名称读取两路输出，对 int16/int32 数据做 SCALE 反量化。X5 输出末尾可能多一维 1。返回独立的 float32 数组 `(1,K,2W)` 和 `(1,K,2H)`。
3. **`postprocess`** 取各轴首个最大值的索引并除以 2。用 float64 将坐标映射回原图，返回 float32 三元组，分数不做 softmax。

| Target | march | opset | NV12 | File |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `rtmpose_<id>_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `rtmpose_<id>_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `rtmpose_<id>_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `rtmpose_<id>_s600.hbm` |

| Variant | id | H × W | simcc_x | simcc_y |
| --- | --- | --- | --- | --- |
| hand-21 | hand_21 | 256 × 256 | 1×21×512 | 1×21×512 |
| body-17 | body_17 | 256 × 192 | 1×17×384 | 1×17×512 |
| wholebody-133 | wholebody_133 | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="troubleshooting"></a>
## 故障排查

- **模型缺失**　检查 `--model-path` 指向的本地 BIN 或 HBM。
- **平台或形状不匹配**　核对板卡、后缀和 `--variant`。主机预览时显式指定 `--target`。
- **关键点偏移**　按原图像素坐标为每个目标单独提供紧贴边界的框。
