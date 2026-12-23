[English](README.md) | 简体中文

# RTMPose Python 接口

<a id="overview"></a>
## 概述

每次调用 `RTMPose.predict` 处理一个手部、人体或全身框。

<a id="directory"></a>
## 目录

`main.py` 管理会话，`cli.py` 解析框并绘制，`pose.py` 实现各阶段，`run.sh` 转发参数。

<a id="environment"></a>
## 环境

使用 Python 3.10、NumPy 1.23、OpenCV 4.6 和系统自带的 `hbm_runtime`。选择配有 X5 DNN 1.24.5 或 S UCP/DNN 3.13.6 的兼容 RDK OS 镜像。 缺少基础包时用 `python3 -m pip install numpy opencv-python`。SDK 仅板端使用，列举和预览仅依赖标准库。

<a id="usage"></a>
## 使用

在仓库根按[手动准备](../../model/README_cn.md)编译，将 X5 人体模型复制到下列路径。无参数会报缺少文件。仅传必填参数时自动识别板卡并使用整图。

在 S 系列板端按[下载说明](../../model/README_cn.md)取得模型，将示例中的 `x5` 改为实际板型，并使用对应的 HBM 路径。

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --image datasets/coco/assets/bus.jpg --model-path "$MODEL" --no-save
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --dry-run --bbox '[[48,390,245,905],[221,400,345,860]]'
```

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
| `--list-models` | flag | `false` | 列出编译配置档 |
| `--dry-run` | flag | `false` | 只检查参数 |

<a id="results"></a>
## 结果

退出码 0 表示成功，按框顺序打印 JSON，每框一个 `K × 3` 数组。三列分别为原图未裁剪的 x、y 像素和两轴峰值的较小值。分数可能为负或超过 1。阈值只影响 `pose.png` 中的黄色标记。绘制时取最近整数，半整数取偶数。错误返回非零。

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

每个 uint8 HWC BGR 区域绕中心扩展 1.25 倍，保持模型宽高比，双线性采样、越界补黑。`preprocess` 返回独立 NV12 数据与逆仿射信息。X5 按 Y 后接 UV 打包，S 分为 Y [1,H,W,1] 和 UV [1,H/2,W/2,2]。`infer` 按名称核验双头，按 SCALE 反量化有符号 16/32 位整数，返回独立 float32 logits。X5 允许尾部额外单维。`postprocess` 取首个最大值索引，除以 2 后用 float64 逆变换，最终转 float32，不做 softmax。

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

文件缺失时检查 `--model-path`。平台或形状错误时核对板卡身份、配置档及后缀。主机预览需显式目标。每个目标应单独提供紧框。
