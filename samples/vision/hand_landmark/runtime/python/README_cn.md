[English](README.md) | 简体中文

# Python 推理

<a id="overview"></a>
## 概览

用 `HandPipeline.predict()` 提取每只手的 21 个关键点，可用于手势识别、XR/AR 交互和机器人遥操作。

`PalmDetector` 检测手掌并确定旋转区域。`HandLandmark` 从摆正的裁剪图回归二维像素坐标和相对深度，同时判断左右手。

- **模型来源**：[MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- **Python**：支持 RDK X5、S100、S100P、S600 和主机 ONNX 评测
- **C++**：同四款板卡可用[原生运行时](../cpp/README_cn.md)

<a id="directory"></a>
## 目录结构

- `run.sh` 将参数传给 `main.py`，后者读取单张图像，推理后关闭模型。
- `cli.py` 校验参数并保存 JSON。
- `pipeline.py` 实现两个推理阶段与坐标变换。

<a id="environment"></a>
## 环境

板端使用 RDK Ubuntu 22.04 或 24.04 镜像、Python 3.10+、NumPy、OpenCV 4 和随板提供的 `hbm_runtime`。缺少依赖时用系统包管理器安装。

```bash
sudo apt install python3-numpy python3-opencv python3-yaml
python3 -c "import cv2, numpy, hbm_runtime"
```

<a id="usage"></a>
## 使用

在 X5 板端仓库根目录[下载双模型](../../model/README_cn.md)和样图。

使用[自编译模型](../../conversion/README_cn.md)时直接传入模型和图像路径。S 系列请替换目标名称及两个 `.hbm` 文件路径。

- 完整图像需指定 `--image` 和两个模型路径。
- 输入已摆正的单手裁剪图时，用 `--skip-palm` 代替 `--palm-model FILE`。

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image
bash "$S/runtime/python/run.sh" --list-models
bash "$S/runtime/python/run.sh" --target x5 --dry-run
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" \
  --output-dir "$O/result"
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" \
  --output-dir "$O/result" --max-hands 1 --no-save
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
| `--list-models` | flag | `false` | 列出支持的模型对 |
| `--dry-run` | flag | `false` | 预览参数，不加载 SDK |

<a id="results"></a>
## 结果

推理成功后退出码为 0，终端打印 JSON 数组。默认文件为 `outputs/hands.json`，上例保存到 `$O/result/hands.json`。

| 字段 | 含义 |
| --- | --- |
| `hand_flag` | 手部存在概率 |
| `handedness` | 右手概率 |
| `label` | `handedness ≥ 0.5` 时为 `Right`，否则为 `Left` |
| `landmarks` | 按[骨架索引](../../README_cn.md#expected-results)排列的 21 组浮点 XYZ |

XY 是以原图左上角为原点的像素坐标。Z 是按 ROI 边长除以 224 缩放的相对深度，越小越靠近相机。

标签遵循 MediaPipe 镜像自拍约定。非镜像图像若需对应实际左右手，请交换标签。

空数组表示没有手通过阈值筛选。出错时返回非零退出码。

<a id="integration-example"></a>
## 集成示例

### 板端推理

在 X5 仓库根目录使用上方准备的文件。先调用 `predict` 完成整图推理，再分阶段查看各候选区域的结果。

```python
from pathlib import Path
import cv2
from samples.vision.hand_landmark.runtime.python.pipeline import HandPipeline

root = Path.home() / "hand_landmark_outputs"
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

### 主机 FP32 推理

按 [Python 3.11 导出步骤](../../conversion/README_cn.md#export)生成 `palm_11.onnx` 和 `landmark_11.onnx`。

保留指向导出目录的 `$O`，在同一终端的仓库根目录执行。

```bash
mkdir -p "$O"
curl -fSL https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg -o "$O/hand.jpg"
echo "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12  $O/hand.jpg" | sha256sum -c -
export O
python3 - <<'END'
import os, cv2
from pathlib import Path
from samples.vision.hand_landmark.runtime.python.pipeline import HandPipeline
root = Path(os.environ["O"])
model = HandPipeline(root/"palm_11.onnx", root/"landmark_11.onnx", "onnx")
try:
    print(model.predict(cv2.imread(str(root/"hand.jpg"))))
finally:
    model.close()
END
```

<a id="stage-io"></a>
## 阶段接口

两阶段均接收 uint8 BGR `(H, W, 3)`。后处理须使用当次预处理返回的几何信息。推理返回独立的 float32 数组。

| 方法 | `PalmDetector` | `HandLandmark` |
| --- | --- | --- |
| `preprocess` | 192×192 张量及缩放比例、左边距、上边距 | 224×224 张量及本次采样的 ROI |
| `infer` | `regressors` [1,2016,18]、`classificators` [1,2016,1] | `landmarks` [1,63]、`hand_flag` 和 `handedness` [1,1] |
| `postprocess` | 按分数降序排列的旋转 ROI 列表 | 单手字典或 `None` |

输入边长为 S 时，X5 使用连续 uint8 NV12。UCP 分为 Y [1,S,S,1] 和 UV [1,S/2,S/2,2]。ONNX 使用 [0,1] 范围的 float32 RGB [1,3,S,S]。

1. 原图按连续比例缩放至 192×192，空白处补黑。SSD 在步长 8、16 的网格上每格分别放 2、6 个锚点。
2. 对分数做 sigmoid，按稳定降序执行贪心 NMS。先取最多 `--max-hands` 个候选，再按存在概率筛选。
3. 由手腕指向中指掌指关节的向量计算顺时针弧度 `θ = atan2(dx, −dy)`。沿此方向移动半个框高，裁剪边长取框长边的 2.6 倍。
4. 用仿射逆映射和双线性插值采样 224×224 区域，越界补黑。用同一矩阵将 21 对 XY 映射回原图。

<a id="troubleshooting"></a>
## 故障排查

检查路径和板卡身份，使用 `hrt_model_exec model_info` 检查张量名。元数据不匹配时使用对应的 NV12 输入和 float32 输出配方重新编译。

主机测试时，Python 和 CMake 应使用相同版本的 OpenCV。若原生裁剪结果比对失败，将 `OpenCV_DIR` 指向对应版本的 `OpenCVConfig.cmake` 所在目录。在仓库根目录执行测试。

```bash
python3 -m unittest discover -s samples/vision/hand_landmark/tests -v
```
