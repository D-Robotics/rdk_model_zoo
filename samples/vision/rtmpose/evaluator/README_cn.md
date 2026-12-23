[English](README.md) | 简体中文

# RTMPose 配对评测

<a id="dataset"></a>
## 数据集

body-17 使用 [COCO](https://cocodataset.org/#download) val2017（5000 张），在仓库根执行。wholebody-133 或 hand-21 改用 [COCO-WholeBody v1.0](https://github.com/jin-s13/COCO-WholeBody) 验证标注与相同图片。hand-21 还可使用 [OneHand10K](https://mmpose.readthedocs.io/en/latest/dataset_zoo/2d_hand_keypoint.html) 的 MMPose 测试 JSON，图片根目录与 `file_name` 对应。目标数按标注统计。

```bash
export D="$HOME/rtmpose-work"
mkdir -p "$D"
curl -fL https://images.cocodataset.org/zips/val2017.zip -o "$D/val.zip"
curl -fL https://images.cocodataset.org/annotations/annotations_trainval2017.zip -o "$D/annotations.zip"
unzip "$D/val.zip" -d "$D"
unzip "$D/annotations.zip" -d "$D"
```

<a id="directory"></a>
## 目录

`evaluate.py` 实现两阶段，`sigmas.json` 保存 MMPose 的 133 个 OKS 容差。

<a id="environment"></a>
## 环境

使用 Python 3.10、NumPy 1.23、OpenCV 4.6 和系统自带的 `hbm_runtime`。选择配有 X5 DNN 1.24.5 或 S UCP/DNN 3.13.6 的兼容 RDK OS 镜像。 主机计分使用 Python 3.10 并运行 `python3 -m pip install numpy==1.23.5 opencv-python==4.6.0.66 onnxruntime==1.19.0 xtcocotools==1.14.3`。两端模型、代码和图片须一致。

<a id="command"></a>
## 采集与计分

在两端仓库根使用 Bash 设置 ARGS。板端执行 capture，独立保管打印的 SHA-256。将采集文件复制到主机，在 `read` 时粘贴可信摘要再 score。输出必须为新文件。耗时取决于目标数及两轮推理。

```bash
export D="$HOME/rtmpose-work"
ARGS=(--target x5 --variant body-17 --dataset coco --annotations "$D/annotations/person_keypoints_val2017.json" --images "$D/val2017" --model-path "$D/build/compiled/rtmpose_body_17_x5.bin" --onnx "$D/export/model.onnx" --capture "$D/capture.json")
```

```bash
python3 -m samples.vision.rtmpose.evaluator.evaluate capture "${ARGS[@]}"
```

```bash
read -r DIGEST
python3 -m samples.vision.rtmpose.evaluator.evaluate score "${ARGS[@]}" --sha256 "$DIGEST" --report "$D/report.json"
```

下表参数在对应阶段均必填，无默认值。

| Stage | Flags | Values |
| --- | --- | --- |
| capture / score | `--target`, `--variant`, `--dataset` | x5/s100/s100p/s600 · body-17/hand-21/wholebody-133 · coco/wholebody/onehand10k |
| capture / score | `--annotations`, `--images` | JSON · image root |
| capture / score | `--model-path`, `--onnx`, `--capture` | BIN/HBM · FP32 ONNX · JSON |
| score | `--sha256`, `--report` | capture SHA-256 · JSON |

<a id="metrics"></a>
## 指标

使用非人群真值框，无检测和翻转。按平均峰值分排序。COCO OKS AP 对 0.50–0.95、步长 0.05 求均值，每图最多 20 个预测。全身顺序为人体、脚、脸、左手、右手。手部 AP 左右分开。OneHand10K 按关节统计可见点中距离严格小于 0.2 × 框长边的比例，再对有效关节平均。

<a id="outputs"></a>
## 输出

采集文件保存有序关键点和来源哈希。报告包含 `count`、`source`、`capture_sha256`、`board` 和 `fp32`。须依靠独立保管的摘要识别改动。

<a id="reference-results"></a>
## 参考结果

COCO-WholeBody v1.0 完整验证集共 5,000 张。17 点使用 `--dataset coco` 读取同一 WholeBody JSON 的人体字段，手部与全身使用 `--dataset wholebody`。标注框共 6,352 个人体、1,859 只左手、2,097 只右手。AP 为百分制。FP32 使用 ONNX Runtime 1.19.0，两种导出按表中精度显示相同。

| Target | Body AP | Left AP | Right AP | WholeBody AP |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 72.53 | 67.14 | 62.90 | 58.96 |
| x5 | 70.25 | 65.91 | 61.29 | 56.22 |
| s100 | 72.03 | 67.02 | 62.39 | 58.20 |
| s100p | 72.03 | 67.02 | 62.39 | 58.20 |
| s600 | 72.03 | 67.03 | 62.40 | 58.20 |

编译使用 `--activation-int16`，X5 和 S 人体采用 O1，S 手部与全身采用 O0。每类目标使用来自验证集的 32 张裁剪图校准。剔除全部 160 张校准候选图和 100 张调优图，剩余 4,740 张。此切片上 S 系列最大损失为 0.54 AP。X5 人体、左手、右手、全身分别损失 2.32、0.87、1.44、2.59 AP。自行编译的结果受校准集影响。

<a id="boundaries"></a>
## 适用范围

两端使用同一模型对、图像、框顺序、仿射采样与解码。FP32 输入归一化 RGB，板端输入 NV12，差异包含色彩转换。真值框 AP 以目标已定位为前提。
