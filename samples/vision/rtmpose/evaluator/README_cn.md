[English](README.md) | 简体中文

# RTMPose 精度与性能评测

<a id="dataset"></a>
## 评测数据

按模型选择标注文件。评测脚本从标注中统计有效框数。

- `body-17` 使用 [COCO](https://cocodataset.org/#download) val2017 的 5,000 张图像和人体关键点标注。
- `wholebody-133` 和 `hand-21` 使用同一批图片，搭配 [COCO-WholeBody v1.0](https://github.com/jin-s13/COCO-WholeBody) 验证集标注。
- `hand-21` 还可用 [OneHand10K](https://mmpose.readthedocs.io/en/latest/dataset_zoo/2d_hand_keypoint.html)。选择 MMPose 测试集 JSON，图片根目录需与 `file_name` 对应。

从仓库根目录下载 COCO 数据。解压后图片在 `$D/val2017`，标注在 `$D/annotations`。

```bash
export D="$HOME/rtmpose-work"
mkdir -p "$D"
curl -fL https://images.cocodataset.org/zips/val2017.zip -o "$D/val.zip"
curl -fL https://images.cocodataset.org/annotations/annotations_trainval2017.zip -o "$D/annotations.zip"
unzip "$D/val.zip" -d "$D"
unzip "$D/annotations.zip" -d "$D"
```

<a id="directory"></a>
## 目录结构

- `evaluate.py` 在板端采集关键点，在主机上对比板端与 FP32 模型的精度。
- `sigmas.json` 保存 MMPose 的 133 个关键点容差，用于计算 OKS。

<a id="environment"></a>
## 环境

板端和主机使用相同的代码、图片、标注、编译模型和 FP32 ONNX 模型。

- **板端**　使用 Python 3.10、NumPy 1.23、OpenCV 4.6 和 RDK OS 自带的 `hbm_runtime`。X5 使用 DNN 1.24.5，S 系列使用 UCP/DNN 3.13.6。
- **主机**　在 Python 3.10 环境中安装计分依赖。

```bash
python3 -m pip install numpy==1.23.5 opencv-python==4.6.0.66 onnxruntime==1.19.0 xtcocotools==1.14.3
```

<a id="command"></a>
## 采集与计分

**1. 设置两端参数。** 在板端和主机的仓库根目录使用 Bash，采集和计分文件均需使用新路径。每个框推理两次，耗时随框数增加。

```bash
export D="$HOME/rtmpose-work"
ARGS=(--target x5 --variant body-17 --dataset coco --annotations "$D/annotations/person_keypoints_val2017.json" --images "$D/val2017" --model-path "$D/build/compiled/rtmpose_body_17_x5.bin" --onnx "$D/export/model.onnx" --capture "$D/capture.json")
```

**2. 板端采集。** 单独保存终端打印的 SHA-256，将 `$D/capture.json` 复制到主机。

```bash
python3 -m samples.vision.rtmpose.evaluator.evaluate capture "${ARGS[@]}"
```

**3. 主机计分。** 执行 `read` 时粘贴板端打印的摘要。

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

使用非人群真值框，关闭目标检测和翻转测试。按关键点平均分对预测结果排序。

- **COCO OKS AP**　在 0.50–0.95 范围内按 0.05 的步长取阈值并求平均，每图最多 20 个预测。
- **WholeBody**　关键点依次为人体、脚、脸、左手和右手。手部模型分别计算左右手 AP。
- **OneHand10K PCK@0.2**　可见关键点的距离严格小于框长边的 0.2 倍时计为命中。先按关节统计命中率，再对有可见标注的关节取平均。

<a id="outputs"></a>
## 输出

- `$D/capture.json` 按框顺序保存关键点和源文件哈希。
- `$D/report.json` 包含 `count`、`source`、`capture_sha256`、`board` 和 `fp32`。报告中的 AP 乘以 100 后可与下表对照。

<a id="reference-results"></a>
## 参考结果

### COCO-WholeBody v1.0 精度

验证集共 5,000 张图片，包含 6,352 个人体框、1,859 只左手和 2,097 只右手。AP 按 0–100 计。使用 ONNX Runtime 1.19.0 时，两种 FP32 导出的 AP 四舍五入后相同。

评测 17 个人体关键点时，用 `--dataset coco` 读取 WholeBody JSON 的人体字段。手部和全身使用 `--dataset wholebody`。

| Target | Body AP | Left AP | Right AP | WholeBody AP |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 72.53 | 67.14 | 62.90 | 58.96 |
| x5 | 70.25 | 65.91 | 61.29 | 56.22 |
| s100 | 72.03 | 67.02 | 62.39 | 58.20 |
| s100p | 72.03 | 67.02 | 62.39 | 58.20 |
| s600 | 72.03 | 67.03 | 62.40 | 58.20 |

- **编译**　启用 `--activation-int16`。X5 全部模型与 S 系列人体模型使用 O1，S 系列手部和全身模型使用 O0。
- **校准**　每类目标从验证集选 32 张裁剪图。剔除 160 张校准候选图和 100 张调优图后，剩余 4,740 张。
- **相对 FP32 的 AP 降幅**　在这 4,740 张图上，S 系列最大降幅为 0.54 AP。X5 人体、左手、右手和全身分别下降 2.32、0.87、1.44 和 2.59 AP。更换校准集会影响结果。

<a id="performance"></a>
## 板端吞吐量

下表为 X5 DNN 1.24.5 和 S UCP 3.13.6 下单路 / 双路的总 FPS。Runtime 使用 `hrt_model_exec perf` 测速。C++ 吞吐量涵盖预处理、推理、解码和结果核对。

| Target | Variant | Runtime FPS 1 / 2 | C++ FPS 1 / 2 |
| --- | --- | ---: | ---: |
| x5 | body-17 | 99.65 / 94.45 | 64.14 / 92.95 |
| x5 | hand-21 | 39.85 / 41.88 | 34.52 / 41.77 |
| x5 | wholebody-133 | 29.32 / 30.50 | 25.45 / 30.53 |
| s100 | body-17 | 965.17 / 1337.59 | 296.99 / 583.98 |
| s100 | hand-21 | 289.75 / 317.04 | 143.96 / 284.82 |
| s100 | wholebody-133 | 281.79 / 307.52 | 162.85 / 307.15 |
| s100p | body-17 | 1201.98 / 1715.43 | 385.40 / 752.85 |
| s100p | hand-21 | 324.87 / 352.73 | 174.72 / 339.39 |
| s100p | wholebody-133 | 322.11 / 350.71 | 196.89 / 349.48 |
| s600 | body-17 | 1441.80 / 2841.93 | 560.09 / 1046.54 |
| s600 | hand-21 | 511.70 / 950.81 | 299.14 / 568.38 |
| s600 | wholebody-133 | 505.50 / 934.35 | 278.53 / 527.27 |

### 复现测速

在板端仓库根目录准备[对应模型](../model/README_cn.md)和 [C++ 依赖](../runtime/cpp/README_cn.md#dependencies)。X5 每次计时前检查所有 CPU 调频策略均为 `performance`。

```bash
export D="$HOME/rtmpose-work"
export TARGET=s100
export MODEL="$D/models/rtmpose_body_17_${TARGET}.hbm"
export PATH="/usr/hobot/bin:/usr/sbin:$PATH"
cmake -S samples/vision/rtmpose/runtime/cpp -B "$D/bench-$TARGET" -DRDK_TARGET="$TARGET" -DCMAKE_BUILD_TYPE=Release
cmake --build "$D/bench-$TARGET" --target rtmpose_bench -j2
for n in 1 2; do
  hrt_model_exec perf --model_file "$MODEL" --thread_num "$n" --frame_count 1000
  "$D/bench-$TARGET/rtmpose_bench" "$MODEL" body-17 datasets/coco/assets/bus.jpg "$n" 48 390 245 905
done
```

- **输入**　人体和全身模型使用上面的公交车图片和人物框。手部模型使用 OneHand10K [33.jpg](https://raw.githubusercontent.com/open-mmlab/mmpose/v1.3.2/tests/data/onehand10k/33.jpg) 和框 `61 154 95 222`。同步更换模型文件和变体。
- **C++**　每路独立会话，预热 20 次后测量 500 帧。OpenCV 使用全部在线 CPU。计时不含文件读写、图片解码和绘制。
- **`FRAME`**　依次为流编号、预处理、推理、关键点解码和总耗时，时间单位为毫秒。
- **`BENCH`**　依次为流数、每路帧数、预热次数、OpenCV 线程数和共同耗时（毫秒）。总 FPS 为 `1000 × 流数 × 每路帧数 / 共同耗时`。

<a id="boundaries"></a>
## 适用范围

真值框 AP 衡量目标位置已知时的姿态精度。两端使用同一模型对、图像、框顺序、仿射采样和解码方法。FP32 使用归一化 RGB，板端使用 NV12，因此差异包含色彩转换。
