[English](README.md) | 简体中文

# OSNet 评测

<a id="dataset"></a>
## 数据集

按数据集条款取得 [Market-1501-v15.09.15](https://drive.google.com/file/d/0B8-rUzbwVRk0c054eEozWG9COHM/view)，解压到 /data/Market-1501-v15.09.15。

预期目录包括 bounding_box_train（12936）、query（3368）、bounding_box_test（排除 pid=-1 后 15913）。

归档 MD5 为 65005ab7d12ec1c44de4eeafe813e68a。训练图只作校准，完整评测使用 query + gallery。

<a id="directory"></a>
## 目录

main.py 采集或复算特征；metrics.py 定义检索协议；evidence/ 保存原始测量及来源身份。

<a id="environment"></a>
## 环境

板端采集使用 Python Sample 相同的 Runtime 和预处理。主机 ONNX 采集另需 ONNX Runtime；采集/评分需要 NumPy/Pillow。已有特征可在主机无板端 SDK 时评分，每份特征矩阵约 40 MB，另需数据集空间。使用 hrt_model_exec 测量 Runtime 吞吐量，C++ 程序另测端到端耗时。

<a id="command"></a>
## 命令

在仓库根目录执行，输出目录必须是新目录。第一条在 X5 执行，后两条在主机执行。采集和评分总耗时取决于设备，单独测速请使用下方基准命令。

```bash
python3 samples/vision/osnet/evaluator/main.py \
  --dataset /data/Market-1501-v15.09.15 \
  --model-path samples/vision/osnet/model/spatial-rgb-late8.bin \
  --output-dir /data/osnet-eval-x5
python3 samples/vision/osnet/evaluator/main.py --backend onnx \
  --dataset /data/Market-1501-v15.09.15 \
  --model-path /work/weights/osnet_x1_0_spatial.onnx --output-dir /data/osnet-eval-float
python3 samples/vision/osnet/evaluator/main.py \
  --dataset /data/Market-1501-v15.09.15 \
  --capture-dir /data/osnet-eval-x5 --output-dir /data/osnet-score-raw --raw
```

| Parameter | Default | Meaning |
| --- | --- | --- |
| --dataset | required | Market1501 root / 数据集根目录 |
| --output-dir | required | New result directory / 新结果目录 |
| --capture-dir | null | Re-score saved raw features / 复算特征 |
| --backend | x5 | x5 / s100 / s100p / s600 / onnx / 执行后端 |
| --model-path | null | Required for capture / 采集必需 |
| --variant | spatial-rgb-late8 | Registered variant / 登记版本 |
| --capture-only | false | Save features for later scoring / 仅采集特征 |
| --onnx-threads | 4 | ONNX CPU threads / ONNX CPU 线程数 |
| --raw | false | Score without L2 / 不做 L2 检索 |

<a id="metrics"></a>
## 指标

按文件名排序，排除 pid=-1，保留 pid=0 干扰图。每个 query 排除同身份同摄像头的 gallery。Rank-1 为首个有效检索命中率；mAP 平均每个 query 在正确匹配位置的精度。默认使用 L2 归一化后的平方欧氏距离，排序等价于余弦；--raw 使用未归一化特征。不做 reranking，无有效匹配的 query 不计入分母。

<a id="outputs"></a>
## 输出

`features.npy` 按 `manifest.json` 的顺序保存原始特征。`--capture-only` 写入 `capture.json`。复算时按 `dataset-sha256.json` 核对图像字节。`accuracy.json` 包含 `rank1_percent`、`mAP_percent`、`valid_queries`、`distance` 和 `provenance`。

<a id="reference-results"></a>
## 参考结果

### X5 各版本（2026-10-29）

| x1.0 variant | Rank-1 | mAP | C++ E2E P50 / P95 |
| --- | --- | --- | --- |
| FP32 reference | 94.2399% | 83.5696% | — |
| spatial-rgb-late8 | 94.0618% | 83.3643% | 8.614 / 9.641 ms |
| spatial-rgb-int16 | 94.2102% | 83.5551% | 9.018 / 10.040 ms |
| spatial-rgb | 93.3195% | 81.7215% | 1.670 / 3.488 ms |

Market1501 包含 3,368 张查询图和 15,913 张图库图。特征经过 L2 归一化，按平方欧氏距离排序，无重排序。与 FP32 相比，late8 和 INT8 的 mAP 分别下降 0.2053 和 1.8481 个百分点。

- X5 使用 libdnn 1.24.5、HBRT 3.15.55.0、BPU 996 MHz，CPU 策略为 `schedutil`。
- batch=1，单流预热 50 次，计时 3,000 次。
- E2E 从已解码的 64×128 RGB 裁剪图开始，包含与 Pillow 等价的 NEON 双线性缩放至 128×256、同步推理和 L2 归一化。解码、检测和匹配在计时范围外。

[原报告](evidence/2026-10-29-report.zh-CN.md) · [测量文件](evidence/README.md)

### X5 spatial-rgb-late8（2026-10-30）

同一 BIN 的 Rank-1 为 94.0618%，mAP 为 83.3643%。FP32 ONNX 基线分别为 94.2399% 和 83.5696%。BPU 频率 996 MHz，CPU 使用 `schedutil` 策略和原生工作线程。[X5 测量结果](evidence/2026-10-30-acceptance.json)

| 路径 | 平均延迟 1 / 2 (ms) | 总吞吐量 1 / 2 (FPS) |
| --- | --- | --- |
| Runtime | 8.189 / 15.048 | 121.936 / 132.422 |
| C++ E2E | 8.768 / 15.071 | 114.040 / 132.530 |

### S 系列 INT16（2026-10-30）

| Target | Rank-1 | mAP | Runtime FPS 1 / 2 | C++ E2E ms 1 / 2 | C++ FPS 1 / 2 |
| --- | --- | --- | --- | --- | --- |
| S100 | 94.0914% | 83.5073% | 534.01 / 622.06 | 2.263 / 3.202 | 441.87 / 623.81 |
| S100P | 94.0914% | 83.5073% | 655.52 / 779.28 | 1.832 / 2.560 | 545.71 / 780.36 |
| S600 | 94.0914% | 83.5121% | 816.89 / 1008.27 | 1.515 / 1.973 | 660.05 / 1012.55 |

S100、S100P 和 S600 分别使用专用的 INT16 激活 HBM，运行于 BPU 核心 0（`core_id=1`），使用 UCP/DNN 3.13.6 和 HBRT 4.7.5。各板均采用全量数据集和相同的 FP32 基线，每项指标允许下降 1 个百分点。

10 月 30 日两张表中的 1 / 2 分别表示 Runtime 提交并发数或 C++ 原生工作线程数。各组预热 20 帧，计时 3 轮，Runtime 每轮共 200 帧，C++ 每流每轮 200 帧。C++ E2E 为平均延迟。板卡保持原有时钟策略。

[S 系列测量结果](evidence/2026-10-30-s-series-acceptance.json) · [测量命令](S_SERIES_cn.md)

### 模型规模

x1.0 推理路径含 2,169,508 个参数，计算量为 0.978875392 GMAC。每个 Conv/Linear MAC 计两次运算时为 1.957750784 GFLOPs。[上游表格](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html)使用 256×128 输入，每个 MAC 计一次。

- x1.0 约为 2.2 M 参数、0.98 GFLOPs。
- 上游 x0.25、x0.5、x0.75 的参数量约为 0.2/0.6/1.3 M，计算量分别约为 0.08/0.27/0.57 GFLOPs。

<a id="boundaries"></a>
## 适用范围

完整评分需要全部查询图和图库图，以及 512 维特征。32 张固定裁剪图用于单独核对预处理和原始特征。模型或缩放方式变更后应重新测量。

### 板端采集与主机评分

```bash
python3 samples/vision/osnet/evaluator/main.py --backend onnx --model-path /absolute/spatial.onnx --dataset /absolute/Market1501 --output-dir /absolute/new/float
python3 samples/vision/osnet/evaluator/main.py --backend x5 --model-path /absolute/spatial-rgb-late8.bin --dataset /absolute/Market1501 --output-dir /absolute/new/board --capture-only
python3 samples/vision/osnet/evaluator/main.py --capture-dir /absolute/new/board --dataset /absolute/Market1501 --output-dir /absolute/new/board-score
```

### 复现测量

确保 Git 工作区干净，在 `samples/vision/osnet/evaluator` 下执行以下 Workbench 命令，替换路径并填写完整的 SHA-256 镜像 ID。冻结配置记录源码、模型、数据集字节、输入，以及 Rank-1 和 mAP 各 0.01 的绝对下降上限。

```bash
python3 workbench.py measure --weights WEIGHTS --output MEASUREMENT
python3 workbench.py freeze --workspace WB --dataset DATASET --model BIN --measurement MEASUREMENT --guide GUIDE --fixture FIXTURE --build-id ID --image-id IMAGE_ID
```

使用固定输入运行 `hrt_model_exec perf`，并发数分别为 1 和 2。独立进程预热 20 帧，每种设置计时 3 轮，每轮共 200 帧。按 [C++ 测速说明](../runtime/cpp/README_cn.md#run) 测量单流和双流，保存逐帧耗时及测量前、中、后的环境记录。

用 `hb_perf` 为该 BIN 生成 OE 报告。板端结果放在 `runs/benchmark/BUILD/work/board`。以下命令按总帧数和共同墙钟时间计算吞吐量，再打包模型、`release.json`、`SHA256SUMS` 和 `oe_report.html`。

```bash
python3 workbench.py aggregate-runtime --logs LOGS --input INPUT_BIN --output PERFORMANCE
python3 stage_local.py --workspace WB --build-id BUILD --float-run-id FLOAT_BUILD --oe-run-id OE_BUILD
```
