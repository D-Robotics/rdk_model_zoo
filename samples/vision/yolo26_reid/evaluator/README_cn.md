[English](README.md) | 简体中文

# YOLO26 ReID 检索精度与性能评测

<a id="dataset"></a>
## 数据集

按数据集条款获取 [Market-1501-v15.09.15](https://drive.google.com/file/d/0B8-rUzbwVRk0c054eEozWG9COHM/view)，将 `MARKET1501_ROOT` 指向解压目录。

压缩包 MD5 为 `65005ab7d12ec1c44de4eeafe813e68a`。评测前核对各目录的 JPEG 数量。

| 目录 | 图片数 | 用途 |
| --- | ---: | --- |
| `bounding_box_train/` | 12,936 | 从中选取 32 张校准图 |
| `query/` | 3,368 | 查询图 |
| `bounding_box_test/` | 15,913 | 去掉 `-1_*` 干扰图后的有效图库 |

```bash
ROOT="${MARKET1501_ROOT:?Set MARKET1501_ROOT to Market-1501-v15.09.15}"
set -- "$ROOT"/query/*.jpg
test "$#" -eq 3368 || exit 1
valid=0
for f in "$ROOT"/bounding_box_test/*.jpg; do
  case "$(basename "$f")" in -1_*) ;; *) valid=$((valid + 1)) ;; esac
done
test "$valid" -eq 15913 || exit 1
test "$(find "$ROOT/bounding_box_train" -maxdepth 1 -name '*.jpg' | wc -l)" -eq 12936 || exit 1
```

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── eval_yolo_reid.py  # 检索精度（evaluate）与双语言比对（parity）
├── README.md
└── README_cn.md
```

评测脚本复用 [OSNet 的 Market-1501 指标实现](../../osnet/evaluator/metrics.py)，从 `<pid>_c<camera>...` 文件名读取身份和相机编号。

<a id="environment"></a>
## 环境

- **公共依赖** Python 3.10+、NumPy 和 OpenCV 4.x。除数据集外，每份全量特征矩阵约占 40 MB。
- **主机** 安装 ONNX Runtime，按目标板卡[导出 FP32 模型](../conversion/README_cn.md#export)。
- **板端** 使用带 `hbm_runtime` 的 RDK 镜像，[下载对应模型](../model/README_cn.md#preparation)。双语言比对和测速还需[编译 C++ 程序](../runtime/cpp/README_cn.md#build)。

<a id="command"></a>
## 评测命令

在 `samples/vision/yolo26_reid/evaluator` 下执行。每次运行请指定新输出目录。

### 1. 在主机上计算 FP32 基线

```bash
ROOT="${MARKET1501_ROOT:?Set MARKET1501_ROOT to Market-1501-v15.09.15}"
WORK_DIR="${WORK_DIR:-$HOME/yolo26_reid_work}"
python3 eval_yolo_reid.py evaluate --backend onnx --dataset "$ROOT" \
  --model "$WORK_DIR/onnx/yolo26n-reid_op11.onnx" --output-dir "$WORK_DIR/eval-n-onnx"
```

### 2. 在 X5 上评测精度并比对 Python 和 C++ 结果

```bash
ROOT="${MARKET1501_ROOT:?Set MARKET1501_ROOT to Market-1501-v15.09.15}"
WORK_DIR="${WORK_DIR:-$HOME/yolo26_reid_work}"
MODEL=../model/x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin
CPP=../runtime/cpp/build/x5/yolo26_reid
python3 eval_yolo_reid.py evaluate --backend x5 --dataset "$ROOT" \
  --model "$MODEL" --output-dir "$WORK_DIR/eval-n-x5"
python3 eval_yolo_reid.py parity --backend x5 --dataset "$ROOT" \
  --model "$MODEL" --cpp "$CPP" --output-dir "$WORK_DIR/parity-n-x5"
```

| 参数 | 模式 | 默认值 | 取值 |
|---|---|---|---|
| `--dataset` | evaluate, parity | 必填 | 包含 `query` 与 `bounding_box_test` 的 Market-1501 根目录 |
| `--model` | evaluate, parity | 必填 | 对应的 `.onnx`、`.bin` 或 `.hbm` 制品 |
| `--output-dir` | evaluate, parity | 必填 | 新输出目录 |
| `--backend` | evaluate | `onnx` | `onnx`、`x5`、`s100`、`s100p` 或 `s600` |
| `--backend` | parity | 必填 | `x5`、`s100`、`s100p` 或 `s600` |
| `--batch-size` | evaluate, parity | `100` | 每隔多少张图写入一次特征（正整数） |
| `--ort-threads` | evaluate | `null`（实际 4） | 正整数 ONNX Runtime 算子内线程数，仅用于 `--backend onnx` |
| `--cpp` | parity | 必填 | 原生 `yolo26_reid` 可执行文件 |
| `--min-cosine` | parity | `0.999999` | 接受的最小逐行余弦相似度（-1 到 1） |

全量评测读取 19,281 张图、保存特征，再逐条查询图库。可根据 `Captured` 进度估算特征提取耗时。双语言比对会逐图启动 C++ 程序。

### 3. 单路与双路测速

在 X5 上沿用第 2 步的 `MODEL` 与 `CPP`。用 `hrt_model_exec perf` 测 BPU 吞吐，用内置行人图测 C++ 端到端吞吐。

```bash
for streams in 1 2; do
  hrt_model_exec perf --model_file "$MODEL" --thread_num "$streams"
  "$CPP" --model-path "$MODEL" --test-img ../test_data/person.jpg \
    --benchmark --pipeline-streams "$streams" --warmup 20 --runs 200 --rounds 3 \
    --json "timing-$streams.json"
done
```

<a id="metrics"></a>
## 指标

脚本按文件名排序，过滤 PID 为 `-1` 的图片。每次查询排除同人同相机的图库图，跳过没有跨相机匹配的查询。特征经 L2 归一化后按平方欧氏距离稳定排序，不做重排序。

| 指标 | 计算方法 |
| --- | --- |
| Rank-1 | 首位检索结果身份正确的查询占有效查询的比例 |
| mAP | 先对每条查询的所有命中位置取平均精度，再对有效查询求平均 |
| `min_cosine` / `mean_cosine` | 取排序后的前 100 张查询图，两端特征以 float64 再次归一化后逐行点乘，统计最小值和均值 |
| HRT FPS | `hrt_model_exec` 测得的板端运行时吞吐 |
| C++ E2E FPS | 从内存 BGR 图像到单位向量，各路计时总帧数除以实际耗时（秒），不含文件读写 |

<a id="outputs"></a>
## 输出文件

两个子命令都会打印指标，并将以下文件保存到 `--output-dir`。

| 模式 | 特征文件 | `metrics.json` 主要字段 |
| --- | --- | --- |
| `evaluate` | `features.npy` · float32 `(19281, 512)`，查询图在前 | `rank1_percent`、`mAP_percent`、`valid_queries`、`samples`、`normalized`、`distance`、`reranking`、`ort_threads`（ONNX） |
| `parity` | `features.npy`（Python）、`cpp.npy`（C++），均为 float64 `(100, 512)` | `min_cosine`、`mean_cosine`、`min_cosine_threshold`、`status`、`cpp_sha256`、`paths` |

- 两份报告均记录模型和数据集的 SHA-256、后端、运行时版本、输入尺寸及查询和图库数量。数据集摘要由有序相对路径与文件摘要计算。
- `parity` 将结果写入 `status`（`passed` 或 `failed`）。若 `min_cosine` 低于 `--min-cosine`，脚本保存报告后以退出码 1 结束。
- 测速循环在当前目录生成 `timing-1.json` 和 `timing-2.json`，字段见 [C++ 结果说明](../runtime/cpp/README_cn.md#results-interpretation)。

<a id="reference-results"></a>
## 参考结果

### Market-1501 检索精度与双语言相似度

MSMT17 训练版和 Market-1501 微调版（`-market`）均使用同一组 3,368 张查询图和 15,913 张有效图库图。FP32 基线采用各板卡编译时的 ONNX 图。

mAP 降幅为 FP32 减去板端 mAP，单位为百分点（pp）。40 组结果介于 -0.89 和 +4.83 pp 之间，均低于 5.0 pp。双语言最小余弦相似度为 0.9999999999999994。

| 变体 | 平台 | FP32 Rank-1 (%) | FP32 mAP (%) | 板端 Rank-1 (%) | 板端 mAP (%) | mAP 降幅 (pp) | 百图最小余弦 |
|---|---|---|---|---|---|---|---|
| yolo26n-reid | X5 | 37.95 | 15.89 | 36.37 | 15.09 | +0.81 | 0.9999999999999996 |
| yolo26n-reid | S100 | 37.95 | 15.89 | 36.46 | 15.32 | +0.57 | 0.9999999999999996 |
| yolo26n-reid | S100P | 37.95 | 15.89 | 36.46 | 15.32 | +0.57 | 0.9999999999999996 |
| yolo26n-reid | S600 | 37.95 | 15.89 | 36.82 | 15.44 | +0.45 | 0.9999999999999996 |
| yolo26n-reid-market | X5 | 86.88 | 68.71 | 85.21 | 65.63 | +3.08 | 0.9999999999999996 |
| yolo26n-reid-market | S100 | 86.88 | 68.71 | 83.73 | 63.88 | +4.83 | 0.9999999999999996 |
| yolo26n-reid-market | S100P | 86.88 | 68.71 | 83.73 | 63.88 | +4.83 | 0.9999999999999996 |
| yolo26n-reid-market | S600 | 86.88 | 68.71 | 83.94 | 63.94 | +4.77 | 0.9999999999999994 |
| yolo26s-reid | X5 | 37.92 | 15.79 | 38.00 | 16.28 | -0.49 | 0.9999999999999996 |
| yolo26s-reid | S100 | 37.92 | 15.79 | 38.00 | 16.52 | -0.73 | 0.9999999999999996 |
| yolo26s-reid | S100P | 37.92 | 15.79 | 38.00 | 16.52 | -0.73 | 0.9999999999999996 |
| yolo26s-reid | S600 | 37.92 | 15.79 | 38.24 | 16.52 | -0.73 | 0.9999999999999994 |
| yolo26s-reid-market | X5 | 89.55 | 73.97 | 87.92 | 71.17 | +2.80 | 0.9999999999999996 |
| yolo26s-reid-market | S100 | 89.55 | 73.97 | 87.83 | 70.92 | +3.05 | 0.9999999999999996 |
| yolo26s-reid-market | S100P | 89.55 | 73.97 | 87.83 | 70.92 | +3.05 | 0.9999999999999996 |
| yolo26s-reid-market | S600 | 89.55 | 73.97 | 87.80 | 70.90 | +3.07 | 0.9999999999999996 |
| yolo26m-reid | X5 | 35.63 | 15.44 | 35.60 | 15.60 | -0.16 | 0.9999999999999994 |
| yolo26m-reid | S100 | 35.63 | 15.44 | 36.02 | 15.79 | -0.35 | 0.9999999999999996 |
| yolo26m-reid | S100P | 35.63 | 15.44 | 36.02 | 15.79 | -0.35 | 0.9999999999999996 |
| yolo26m-reid | S600 | 35.63 | 15.44 | 35.66 | 15.76 | -0.32 | 0.9999999999999996 |
| yolo26m-reid-market | X5 | 90.17 | 75.37 | 88.78 | 71.16 | +4.20 | 0.9999999999999996 |
| yolo26m-reid-market | S100 | 90.17 | 75.37 | 88.15 | 70.59 | +4.78 | 0.9999999999999996 |
| yolo26m-reid-market | S100P | 90.17 | 75.37 | 88.15 | 70.59 | +4.78 | 0.9999999999999996 |
| yolo26m-reid-market | S600 | 90.17 | 75.37 | 87.68 | 70.58 | +4.79 | 0.9999999999999996 |
| yolo26l-reid | X5 | 44.27 | 20.50 | 44.83 | 20.61 | -0.12 | 0.9999999999999996 |
| yolo26l-reid | S100 | 44.27 | 20.50 | 44.09 | 20.59 | -0.10 | 0.9999999999999996 |
| yolo26l-reid | S100P | 44.27 | 20.50 | 44.09 | 20.59 | -0.10 | 0.9999999999999996 |
| yolo26l-reid | S600 | 44.27 | 20.50 | 44.15 | 20.59 | -0.10 | 0.9999999999999996 |
| yolo26l-reid-market | X5 | 91.60 | 78.41 | 91.24 | 77.08 | +1.33 | 0.9999999999999996 |
| yolo26l-reid-market | S100 | 91.60 | 78.41 | 91.12 | 76.98 | +1.43 | 0.9999999999999996 |
| yolo26l-reid-market | S100P | 91.60 | 78.41 | 91.12 | 76.98 | +1.43 | 0.9999999999999996 |
| yolo26l-reid-market | S600 | 91.60 | 78.41 | 91.30 | 77.00 | +1.41 | 0.9999999999999996 |
| yolo26x-reid | X5 | 38.54 | 17.45 | 38.60 | 17.87 | -0.42 | 0.9999999999999996 |
| yolo26x-reid | S100 | 38.54 | 17.45 | 39.58 | 18.33 | -0.89 | 0.9999999999999996 |
| yolo26x-reid | S100P | 38.54 | 17.45 | 39.58 | 18.33 | -0.89 | 0.9999999999999996 |
| yolo26x-reid | S600 | 38.54 | 17.45 | 39.43 | 18.27 | -0.82 | 0.9999999999999996 |
| yolo26x-reid-market | X5 | 90.50 | 76.41 | 90.11 | 75.17 | +1.25 | 0.9999999999999996 |
| yolo26x-reid-market | S100 | 90.50 | 76.41 | 89.58 | 74.97 | +1.44 | 0.9999999999999994 |
| yolo26x-reid-market | S100P | 90.50 | 76.41 | 89.58 | 74.97 | +1.44 | 0.9999999999999994 |
| yolo26x-reid-market | S600 | 90.50 | 76.41 | 89.52 | 74.94 | +1.47 | 0.9999999999999996 |

### 各板卡与变体的吞吐量

每组 FPS 依次为单路、双路吞吐。CPU 和 BPU 频率取自运行期间的 sysfs 记录，温度区间覆盖运行前后采样的所有热区。

| 变体 | 平台 | HRT FPS (1 / 2) | C++ E2E FPS (1 / 2) | CPU / BPU (MHz) | 温度 (°C) |
|---|---|---|---|---|---|
| yolo26n-reid | X5 | 235.01 / 252.16 | 156.00 / 252.66 | 1500 / 996 | 47.93–53.84 |
| yolo26n-reid | S100 | 1627.38 / 2991.41 | 651.25 / 923.72 | 1500 / 1000 | 48.03–51.88 |
| yolo26n-reid | S100P | 2076.50 / 3623.78 | 799.50 / 1246.14 | 2000 / 1500 | 45.47–50.60 |
| yolo26n-reid | S600 | 2356.68 / 4123.54 | 880.27 / 1508.00 | 2100 / 1500 | 41.64–44.64 |
| yolo26n-reid-market | X5 | 233.12 / 250.43 | 155.38 / 250.87 | 1500 / 996 | 52.43–55.99 |
| yolo26n-reid-market | S100 | 1757.14 / 3204.72 | 635.91 / 966.47 | 1500 / 1000 | 48.03–51.88 |
| yolo26n-reid-market | S100P | 2162.75 / 3639.61 | 824.22 / 1269.32 | 2000 / 1500 | 41.79–47.85 |
| yolo26n-reid-market | S600 | 2415.40 / 4357.01 | 897.05 / 1528.73 | 2100 / 1500 | 41.46–44.27 |
| yolo26s-reid | X5 | 127.87 / 132.87 | 100.10 / 132.87 | 1500 / 996 | 52.43–56.33 |
| yolo26s-reid | S100 | 1033.82 / 1441.71 | 522.94 / 969.67 | 1500 / 1000 | 48.03–51.15 |
| yolo26s-reid | S100P | 1333.16 / 1920.93 | 662.26 / 1228.58 | 2000 / 1500 | 43.26–49.13 |
| yolo26s-reid | S600 | 1613.48 / 2634.04 | 766.90 / 1412.47 | 2100 / 1500 | 41.64–44.64 |
| yolo26s-reid-market | X5 | 126.57 / 131.47 | 99.38 / 131.46 | 1500 / 996 | 52.82–56.53 |
| yolo26s-reid-market | S100 | 1075.78 / 1550.77 | 538.60 / 994.01 | 1500 / 1000 | 47.30–51.15 |
| yolo26s-reid-market | S100P | 1363.91 / 2030.42 | 668.99 / 1245.17 | 2000 / 1500 | 42.53–48.40 |
| yolo26s-reid-market | S600 | 1741.55 / 2971.99 | 792.27 / 1446.82 | 2100 / 1500 | 40.91–44.17 |
| yolo26m-reid | X5 | 71.98 / 73.57 | 62.30 / 73.45 | 1500 / 996 | 53.40–57.36 |
| yolo26m-reid | S100 | 541.60 / 637.12 | 361.23 / 635.70 | 1500 / 1000 | 47.30–51.70 |
| yolo26m-reid | S100P | 711.71 / 860.84 | 466.33 / 856.56 | 2000 / 1500 | 45.47–50.60 |
| yolo26m-reid | S600 | 990.49 / 1292.59 | 581.53 / 1125.09 | 2100 / 1500 | 39.81–43.33 |
| yolo26m-reid-market | X5 | 72.21 / 73.84 | 62.47 / 73.70 | 1500 / 996 | 50.81–56.04 |
| yolo26m-reid-market | S100 | 558.49 / 661.48 | 366.49 / 655.75 | 1500 / 1000 | 45.83–49.68 |
| yolo26m-reid-market | S100P | 733.34 / 895.05 | 469.41 / 880.53 | 2000 / 1500 | 45.47–50.60 |
| yolo26m-reid-market | S600 | 1026.44 / 1351.37 | 599.40 / 1140.02 | 2100 / 1500 | 41.28–44.25 |
| yolo26l-reid | X5 | 49.34 / 50.11 | 44.62 / 50.04 | 1500 / 996 | 53.70–57.51 |
| yolo26l-reid | S100 | 431.38 / 491.86 | 306.31 / 490.96 | 1500 / 1000 | 45.83–49.68 |
| yolo26l-reid | S100P | 567.25 / 662.98 | 398.15 / 661.14 | 2000 / 1500 | 41.05–47.66 |
| yolo26l-reid | S600 | 783.09 / 965.40 | 503.86 / 973.16 | 2100 / 1500 | 39.08–42.04 |
| yolo26l-reid-market | X5 | 49.96 / 50.74 | 45.08 / 50.67 | 1500 / 996 | 53.84–57.60 |
| yolo26l-reid-market | S100 | 431.43 / 490.90 | 306.25 / 487.58 | 1500 / 1000 | 45.09–49.68 |
| yolo26l-reid-market | S100P | 565.47 / 652.54 | 394.88 / 649.43 | 2000 / 1500 | 41.79–47.66 |
| yolo26l-reid-market | S600 | 782.02 / 962.22 | 504.36 / 971.63 | 2100 / 1500 | 37.06–42.96 |
| yolo26x-reid | X5 | 26.42 / 26.64 | 25.00 / 26.65 | 1500 / 996 | 53.84–58.29 |
| yolo26x-reid | S100 | 229.12 / 245.36 | 187.96 / 245.14 | 1500 / 1000 | 45.83–51.88 |
| yolo26x-reid | S100P | 319.03 / 345.08 | 256.07 / 344.46 | 2000 / 1500 | 45.47–50.60 |
| yolo26x-reid | S600 | 431.19 / 479.45 | 329.17 / 642.88 | 2100 / 1500 | 40.18–43.24 |
| yolo26x-reid-market | X5 | 26.51 / 26.73 | 25.09 / 26.73 | 1500 / 996 | 48.37–57.07 |
| yolo26x-reid-market | S100 | 227.42 / 243.61 | 187.22 / 243.56 | 1500 / 1000 | 45.83–49.68 |
| yolo26x-reid-market | S100P | 312.18 / 338.06 | 253.33 / 337.77 | 2000 / 1500 | 44.73–50.60 |
| yolo26x-reid-market | S600 | 425.26 / 474.63 | 327.28 / 638.48 | 2100 / 1500 | 40.18–43.52 |

### 各板卡 10 个变体的 FPS 范围

| 板卡 | HRT 单路 | HRT 双路 | C++ 端到端单路 | C++ 端到端双路 |
| --- | ---: | ---: | ---: | ---: |
| X5 | 26.42–235.01 | 26.64–252.16 | 25.00–156.00 | 26.65–252.66 |
| S100 | 227.42–1757.14 | 243.61–3204.72 | 187.22–651.25 | 243.56–994.01 |
| S100P | 312.18–2162.75 | 338.06–3639.61 | 253.33–824.22 | 337.77–1269.32 |
| S600 | 425.26–2415.40 | 474.63–4357.01 | 327.28–897.05 | 638.48–1528.73 |

<a id="boundaries"></a>
## 适用范围

- **ONNX** 先将 BGR 转为 [0, 1] 范围的 float32 RGB，再双线性缩放至 448×448，按 NCHW 排列。
- **板端** `Yolo26ReID` 将 BGR 直接拉伸至 448×448 后转为 NV12。每张图应输出一个有限且模长非零的 512 维向量。
- **数据要求** 检索精度使用完整的 Market-1501 划分。双语言比对需要板端后端、原生可执行文件和至少 100 张查询图。
