[English](README.md) | 简体中文

# Python 推理

<a id="overview"></a>
## 概览

本样例使用 [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) 定位手掌，再对每个裁剪区域估计 21 个关键点与左右手。两个网络在同一流水线中执行。

<a id="directory"></a>
## 目录结构

`run.sh` 启动 `main.py`，`cli.py` 选择文件并保存 JSON，`pipeline.py` 实现两阶段与几何变换。

<a id="environment"></a>
## 环境

使用与板卡匹配的 RDK Ubuntu 22.04 或 24.04 镜像、Python 3.10+、NumPy、OpenCV 4 及镜像自带的板端 `hbm_runtime`，保留系统 SDK。

```bash
python3 -c "import cv2, numpy, hbm_runtime"
```

<a id="usage"></a>
## 使用

按[转换指南](../../conversion/README_cn.md)编译两个制品，按下方路径放到 `$O/x5`。S 系列替换为对应板卡及两个 HBM 路径。以下命令从仓库根目录执行。可按[下载说明](../../model/README_cn.md)获取双模型。须显式传入模型路径和图像。无参数时会提示缺少输入或无法识别板卡。只测第二阶段时传入已摆正的手部裁剪图，省略 `--palm-model` 并添加 `--skip-palm`。

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
mkdir -p "$O"
curl -fSL https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg -o "$O/hand.jpg"
echo "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12  $O/hand.jpg" | sha256sum -c -
bash "$S/runtime/python/run.sh" --list-models
bash "$S/runtime/python/run.sh" --target x5 --dry-run
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" --output-dir "$O/result"
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" --output-dir "$O/result" --max-hands 1 --no-save
```

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | 自动探测或指定 x5、s100、s100p、s600 |
| `--palm-model` | path | `null` | 检测模型路径 |
| `--landmark-model` | path | `null` | 关键点模型路径 |
| `--image` | path | `null` | JPEG 或 PNG |
| `--score-thres` | float | `0.5` | 最低手掌分数 |
| `--nms-thres` | float | `0.3` | 超过该 IoU 时抑制 |
| `--hand-thres` | float | `0.5` | 最低存在概率 |
| `--max-hands` | int | `2` | 正整数候选上限 |
| `--output-dir` | path | `outputs` | JSON 目录 |
| `--skip-palm` | flag | `false` | 直接使用已摆正的裁剪图 |
| `--no-save` | flag | `false` | 仅打印 |
| `--list-models` | flag | `false` | 列出手动制品 |
| `--dry-run` | flag | `false` | 预览参数，不加载 SDK |

<a id="results"></a>
## 结果

成功退出码为 0，打印 JSON 数组并默认保存到 `outputs/hands.json`。每只手含存在概率 `hand_flag`、右手概率 `handedness`、标签 `label`（≥ 0.5 为 Right，否则为 Left）与 `landmarks`（21 组 XYZ）。XY 是以原图左上角为原点的像素坐标，Z 为按 ROI 边长 / 224 缩放的相对深度，越小越靠近相机。标签沿用 MediaPipe 镜像自拍约定，非镜像相机若需要解剖学左右手应交换标签。空数组表示没有通过阈值的手，错误返回非零。

<a id="integration-example"></a>
## 集成示例

在 X5 仓库根目录使用上述文件

```python
from pathlib import Path
import cv2
from samples.vision.hand_landmark.runtime.python.pipeline import HandPipeline

root = Path("/home/jasperxzy/work/_sandbox/hand_landmark/outputs")
image = cv2.imread(str(root/"hand.jpg"))
model = HandPipeline(root/"x5/palm/palm.bin", root/"x5/landmark/landmark.bin", "x5")
try:
    print(model.predict(image))
    tensors, context = model.palm.preprocess(image)
    for roi in model.palm.postprocess(model.palm.infer(tensors), context):
        tensors, context = model.landmark.preprocess(image, roi)
        print(model.landmark.postprocess(model.landmark.infer(tensors), context))
finally:
    model.close()
```

<a id="stage-io"></a>
## 阶段接口

192×192 等比例缩放采用连续尺度与黑边。SSD 在步长 8 和 16 的每个网格分别放 2 和 6 个锚点。经 sigmoid 与稳定排序的贪心 NMS 后，用手腕指向中指掌指关节的向量计算 θ = atan2(dx, −dy)。中心沿此方向偏移半个框高，边长取长边的 2.6 倍。仿射逆映射以双线性插值和黑边采样 224×224。先按分数取最多 `--max-hands` 个候选，再过滤存在概率。

预处理接收 uint8 BGR HWC，返回命名张量和当次几何上下文。X5 用连续 NV12，UCP 用 Y [1,H,W,1] 和 UV [1,H/2,W/2,2]。推理返回独立 float32 数组。检测输出 `regressors` [1,2016,18] 和 `classificators` [1,2016,1]。关键点输出 `landmarks` [1,63]、`hand_flag` 与 `handedness` [1,1]。后处理分别返回 ROI 列表和单手字典或 None。

<a id="troubleshooting"></a>
## 故障排查

检查路径和板卡身份，使用 `hrt_model_exec model_info` 检查张量名。元数据不匹配时使用对应的 NV12 输入和 float32 输出配方重新编译。
