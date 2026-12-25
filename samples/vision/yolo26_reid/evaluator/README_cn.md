[English](README.md) | 简体中文

# YOLO26 ReID · Market-1501

<a id="dataset"></a>
## 数据集与输入身份

按数据集条款获取 [Market-1501-v15.09.15](https://drive.google.com/file/d/0B8-rUzbwVRk0c054eEozWG9COHM/view)（原始记录中的压缩包 MD5：`65005ab7d12ec1c44de4eeafe813e68a`），解压到 `$MARKET1501_ROOT`。预期目录包括 `bounding_box_train`（12,936 张训练裁剪图）、`query`（3,368 张查询图）与 `bounding_box_test`（排除 `-1_*` 干扰项后 15,913 张有效图库图）。在本地核对划分：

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

评测使用有序的 `query` 与有效 `bounding_box_test` 记录（3,368 + 15,913 = 19,281 张图）。文件名编码 `<pid>_c<camera>...`；共享 Market-1501 记录解析器会跳过 `-1_*` 图库项。精度评测不使用训练裁剪图，训练目录仅作为选取 32 张校准图的来源。

<a id="directory"></a>
## 目录结构

`eval_yolo_reid.py` 提供 `evaluate` 与 `parity` 两种模式；检索指标复用 `samples/vision/osnet/evaluator/metrics.py`。报告和特征矩阵保存在本目录之外。

<a id="environment"></a>
## 环境

使用 Python 3.10+、NumPy 和 OpenCV 4.x。CPU 评测额外需要 ONNX Runtime；板端评测（`x5`、`s100`、`s100p`、`s600`）需要匹配的 RDK 系统镜像和 `hbm_runtime`。`parity` 还需要 `runtime/cpp` 构建出的原生可执行文件。19,281 行 float32 特征矩阵约占 40 MB，另需预留数据集空间。

<a id="command"></a>
## 命令与保存的输出格式

命令必须指定子命令（`evaluate` 或 `parity`）：

| 参数 | 模式 | 默认值 | 取值 |
|---|---|---|---|
| `--dataset` | evaluate, parity | 必填 | 包含 `query` 与 `bounding_box_test` 的 Market-1501 根目录 |
| `--model` | evaluate, parity | 必填 | 对应的 `.onnx`、`.bin` 或 `.hbm` 制品 |
| `--output-dir` | evaluate, parity | 必填 | 新输出目录（不得已存在） |
| `--backend` | evaluate | `onnx` | `onnx`、`x5`、`s100`、`s100p` 或 `s600` |
| `--backend` | parity | 必填 | `x5`、`s100`、`s100p` 或 `s600` |
| `--batch-size` | evaluate, parity | `100` | 正的特征刷盘间隔 |
| `--ort-threads` | evaluate | `null`（实际 4） | 正整数 ONNX Runtime 算子内线程数，仅用于 `--backend onnx` |
| `--cpp` | parity | 必填 | 原生 `yolo26_reid` 可执行文件 |
| `--min-cosine` | parity | `0.999999` | 接受的最小逐行余弦相似度（-1 到 1） |

`--batch-size` 必须为正数。`--min-cosine` 必须位于 -1 到 1 之间；`parity` 会在 `metrics.json` 中记录 `min_cosine_threshold` 与 `status`（`passed` 或 `failed`），当 `min_cosine < min_cosine_threshold` 时以非零退出码结束。`--ort-threads` 要求 `--backend onnx` 且不小于 1；省略时 ONNX Runtime 使用 4 个算子内线程。全量 19,281 张图的墙钟耗时包含文件读写、预处理、推理、特征保存和指标累计，无法仅凭推理 FPS 推算。百图对照还会为前 100 张排序查询图逐图启动原生程序。实测结果见下文[参考结果](#reference-results)。

在本目录执行。使用新输出路径及已有可写父目录；对照前先编译原生程序。

```bash
ROOT="${MARKET1501_ROOT:?Set MARKET1501_ROOT to Market-1501-v15.09.15}"
WORK_DIR="${WORK_DIR:-$HOME/yolo26_reid_work}"
MODEL=../model/x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin
CPP=../runtime/cpp/build/x5/yolo26_reid
python3 eval_yolo_reid.py evaluate --backend onnx --dataset "$ROOT" --model "$WORK_DIR/onnx/yolo26n-reid_op11.onnx" --output-dir "$WORK_DIR/eval-n-onnx"
python3 eval_yolo_reid.py evaluate --backend x5 --dataset "$ROOT" --model "$MODEL" --output-dir "$WORK_DIR/eval-n-x5"
python3 eval_yolo_reid.py parity --backend x5 --dataset "$ROOT" --model "$MODEL" --cpp "$CPP" --output-dir "$WORK_DIR/parity-n-x5"
```

<a id="metrics"></a>
## 指标与对齐

共享检索协议按文件名排序，排除 PID `-1`，并对每条查询排除同身份且同相机的图库项。特征转换为双精度后做 L2 归一化，使用平方欧氏距离（对单位向量等价于余弦排序）、稳定排序，不做重排序。Rank-1 是首条有效匹配身份正确的查询比例；mAP 对每条查询在命中位置的精度取平均。没有有效跨相机匹配的查询不计入分母，通过 `valid_queries` 报告。

`parity` 在前 100 张排序查询裁剪图上比较 Python 后端与原生可执行文件：两者都在双精度下归一化为单位向量（`features.npy` 以 float64 保存 Python 向量，`cpp.npy` 以 float64 保存原生向量），点积前再次对双方做双精度 L2 归一化，并给出逐行余弦相似度的 `min_cosine` 与 `mean_cosine`。报告还会记录 `min_cosine_threshold`（即 `--min-cosine` 取值，默认 `0.999999`）和 `status`；当 `min_cosine < min_cosine_threshold` 时 `status` 为 `failed`，并在写完 `metrics.json` 后以非零退出码结束。若特征缺失或不是 512 维有限向量会抛出 `ValueError`。

<a id="outputs"></a>
## 输出文件

每个新的 `--output-dir` 包含：

- `evaluate`：形状 `(19281, 512)` 的 float32 `features.npy`（前 3,368 行为查询，后 15,913 行为图库）以及 `metrics.json`，字段包括 `rank1_percent`、`mAP_percent`、`valid_queries`、`normalized: true`、`reranking: false`、`distance: "squared Euclidean"`、`samples: 19281`、`dataset: "Market1501"`、`dataset_sha256`（按顺序拼接 `<相对路径>\0<文件 sha256>` 后的摘要）、`backend`、`runtime_version`、`model_sha256`、`model`、`query: 3368`、`gallery: 15913`、`input_size: 448`，ONNX 后端另有 `ort_threads`。
- `parity`：形状 `(100, 512)` 的 float64 `features.npy`、形状 `(100, 512)` 的 float64 `cpp.npy` 以及 `metrics.json`，字段包括 `min_cosine`、`mean_cosine`、`min_cosine_threshold`、`status`（`passed` 或 `failed`）、`cpp_sha256`、`paths`（100 个文件名）、`dataset`、`dataset_sha256`、`backend`、`runtime_version`、`model_sha256`、`model`、`query: 100`、`gallery: 0`、`input_size: 448`。

脚本将指标对象打印到标准输出，并写入禁止 NaN 的 `metrics.json`。模型与数据集摘要均按块流式计算。

<a id="reference-results"></a>
## 参考结果

全部 40/40 个目标板/变体组合均在完整 Market-1501 划分（3,368 张查询图与 15,913 张有效图库图，单次 19,281 张图）上完成了 FP32 ONNX 基线与板端后端评测；百图 Python/C++ 一致性检查在全部组合通过（最小余弦相似度不低于 0.9999999999999994）。全部 40/40 组合的 mAP 降幅均低于 5.0 pp（区间 -0.89 到 +4.83 pp）。

FP32 使用各平台编译对应的 ONNX 图。Rank-1 与 mAP 为 Market-1501 上的百分比；降幅为 FP32 mAP 减去板端 mAP 的百分点差值，正值表示精度下降。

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

不得把子集采集当作检索精度。每次报告结果都应同时记录 `metrics.json` 中的模型 SHA-256、数据集 SHA-256、后端、运行时版本以及查询/图库数量。

<a id="boundaries"></a>
## 适用范围

`evaluate` 支持 `onnx`、`x5`、`s100`、`s100p` 与 `s600`；要求完整的 Market-1501 `query`（3,368）与有效 `bounding_box_test`（15,913）集合、512 维特征以及固定 448×448 输入几何。ONNX 路径将裁剪图从 BGR 转 RGB、缩放到 [0, 1] 并以双线性插值缩放到 448×448；板端推理使用 `Yolo26ReID`，采用 BGR 直接拉伸到 448×448 后转 NV12。`parity` 仅支持板端后端，需要已存在的原生可执行文件及至少 100 张查询图；它只评测前 100 张排序查询裁剪图，不生成对比图。评测不包含行人检测、跟踪、重排序或跨数据集协议变更；MSMT17 训练权重与 Market-1501 微调权重均使用同一 Market-1501 协议评分。
