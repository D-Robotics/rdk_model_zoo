[English](README.md) | 简体中文

# RTMPose 精细姿态与手部关键点

<a id="overview"></a>
## 概述

本样例基于 [MMPose RTMPose](https://github.com/open-mmlab/mmpose/tree/v1.3.2/projects/rtmpose)，对手或人体区域分别预测横纵坐标的 SimCC 分布。每个目标提供一个框。

<a id="directory"></a>
## 目录

`conversion/` 导出编译，`model/` 提供下载和本地编译说明，`runtime/{python,cpp}/` 执行单图推理，`test_data/` 提供示例框，`evaluator/` 配对评测，`tests/` 离线回归，`NOTICE` 记录 OpenMMLab 上游许可声明。

<a id="support-matrix"></a>
## 平台与配置档

Python 和 C++ 实现下列全部组合。X5 需本地编译。S100、S100P 和 S600 各有三个[可下载模型](model/README_cn.md)。查看[配对 AP](evaluator/README_cn.md#reference-results)和[性能数据](tests/README_cn.md#performance)。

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

<a id="prerequisites"></a>
## 环境前提

使用 Python 3.10、NumPy 1.23、OpenCV 4.6 和系统自带的 `hbm_runtime`。选择配有 X5 DNN 1.24.5 或 S UCP/DNN 3.13.6 的兼容 RDK OS 镜像。 X5 使用 OE 1.2.8，S 系列使用 3.7.0。依赖、中间模型及校准数据需预留数 GB 磁盘，内存需求随校准数量增加。

<a id="quickstart"></a>
## 快速体验

### S100 / S100P / S600

在 S 系列板端的仓库根执行。将 `TARGET` 设为 `s100`、`s100p` 或 `s600`，下载与推理使用同一板型和变体。

```bash
export D="$HOME/rtmpose-work"
export TARGET=s100
python3 -m pip install PyYAML
bash samples/vision/rtmpose/model/download.sh --target "$TARGET" --variant body-17 --output-dir "$D/models"
export MODEL="$D/models/rtmpose_body_17_${TARGET}.hbm"
```

```bash
bash samples/vision/rtmpose/runtime/python/run.sh --target "$TARGET" --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```

### X5

所有命令从仓库根执行。在 x86 Linux 主机的独立 Python 3.10 环境中导出。`D` 指向仓库外目录。

```bash
export D="$HOME/rtmpose-work"
mkdir -p "$D"
export PYTHONPATH="$PWD"
```

```bash
python3 -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install numpy==1.23.5 onnx==1.15.0 onnxruntime==1.19.0 opencv-python==4.6.0.66 mmengine==0.10.7 mmcv==2.1.0 mmdet==3.3.0 xtcocotools==1.14.3 mmpose==1.3.2 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.1/index.html
```

```bash
python3 -m samples.vision.rtmpose.conversion.export --target x5 --variant body-17 --output-dir "$D/export"
```

以下九张人物裁剪图仅供默认 INT8 流程验证。复测精度请参考[评测配置](evaluator/README_cn.md)，使用代表性裁剪图和 `--activation-int16`。部署时使用独立且有代表性的目标图像。

```bash
mkdir -p "$D/people"
python3 - "$D/people" <<'END'
import cv2, sys
from pathlib import Path
im = cv2.imread('datasets/coco/assets/bus.jpg')
for i,(x,y,r,b) in enumerate([(48,390,245,905),(221,400,345,860),(667,375,809,878)]):
    for j in range(3):
        crop = im[y-j*10:b+j*10,x-j*6:r+j*6]
        assert cv2.imwrite(str(Path(sys.argv[1])/f'{i}-{j}.png'), crop)
END
```

在 X5 OE 1.2.8 中挂载仓库和同一工作目录，按挂载位置重新设置环境变量，在 OE 原生 Python 环境编译。

```bash
python3 -m samples.vision.rtmpose.conversion.compile --export-dir "$D/export" --images "$D/people" --output-dir "$D/build"
sha256sum "$D/build/compiled/rtmpose_body_17_x5.bin"
```

将编译结果复制到 X5 的 `D` 下相同相对路径，核对 SHA-256 后运行。

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```

<a id="expected-results"></a>
## 结果确认

退出码 0 时按输入框顺序打印 `1 × 17 × 3` JSON 数组（每个框包含 17 个 `[x,y,score]`），并生成 `$D/results/pose.png`。检查公交车左侧的人体标记。

<a id="entry-points"></a>
## 入口

[权重与编译](conversion/README_cn.md) · [制品](model/README_cn.md) · [Python](runtime/python/README_cn.md) · [C++](runtime/cpp/README_cn.md) · [评估](evaluator/README_cn.md) · [示例](test_data/README_cn.md) · [测试](tests/README_cn.md)

<a id="license"></a>
## 许可

代码使用仓库 [Apache-2.0](../../../LICENSE)，上游声明见 [NOTICE](NOTICE)。再分发前需单独核对权重与训练数据条款。
