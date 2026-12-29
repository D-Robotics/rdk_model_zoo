[English](README.md) | 简体中文

# DStereo 性能与一致性评测

本目录用于测量 DStereo 在 RDK 板端上的推理延迟与 Python/C++ 数值一致性，并记录各平台官方预编译模型的参考性能数据。

<a id="dataset"></a>
## 评测数据

默认使用随仓附带的 1280×720 已极线校正双目样图，来源与相机标定参数记录在 [`../test_data/source.json`](../test_data/source.json)：

- 左目图像：[`../test_data/left.png`](../test_data/left.png)
- 右目图像：[`../test_data/right.png`](../test_data/right.png)

如需在自有双目图像上测速，通过 `--left` 和 `--right` 指定分辨率一致的已校正左右图即可。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── benchmark.py  # Python 端到端延迟测速与 Python/C++ 视差一致性比对脚本
├── README.md     # 英文评测说明
└── README_cn.md  # 中文评测说明
```

<a id="environment"></a>
## 环境

- **运行位置**：RDK X5 / S100 / S600 板端（主机仅支持 `--dry-run`）。
- **依赖**：与 [`../runtime/python/README_cn.md`](../runtime/python/README_cn.md) 相同（Python 3.10、NumPy、OpenCV 与板端 `hbm_runtime`）。
- **代码复用**：直接复用 `runtime/python/depth.py` 中的 `DStereoEstimator` 与 `runtime/python/cli.py` 中的 `select_model`。
- **纯 BPU 测速工具**：板端自带 `hrt_model_exec`。

<a id="command"></a>
## 评估命令

### 1. Python 端到端延迟测速

建议先将 CPU 调频策略切至 `performance`，再在仓库根目录执行：

```bash
# cwd：仓库根目录
python3 samples/vision/dstereo/evaluator/benchmark.py \
  --target s100 --variant v3.1 --warmup 3 --runs 11 \
  --output-json dstereo-bench.json
# 预期：打印 JSON 延迟统计（median_ms / median_fps 等），耗时约 2 秒
```

### 2. Python 与 C++ 输出一致性比对

先用 C++ 运行时生成 `disparity.npy`，再通过 `--compare-npy` 对比：

```bash
# cwd：仓库根目录
python3 samples/vision/dstereo/evaluator/benchmark.py \
  --target s100 --variant v3.1 \
  --compare-npy dstereo-cpp-results/disparity.npy
# 预期：JSON 中新增 parity 字段（max_abs_diff / mean_abs_diff / rmse）
```

### 3. 纯 BPU 推理性能（`hrt_model_exec perf`）

```bash
# cwd：仓库根目录
hrt_model_exec perf \
  --model_file samples/vision/dstereo/model/S100_DStereoV3.1.0_320x576_mix.hbm \
  --thread_num 1 --frame_count 30
```

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | 目标板卡：`auto`、`x5`、`s100`、`s600` |
| `--variant` | str | `auto` | 模型版本：`auto`、`v2.4`、`v2.7`、`v3.1` |
| `--model` | Path | `null` | 显式模型路径；留空时按矩阵解析 `model/<filename>` |
| `--left` | Path | `samples/vision/dstereo/test_data/left.png` | 已校正左图路径 |
| `--right` | Path | `samples/vision/dstereo/test_data/right.png` | 已校正右图路径 |
| `--fx` | float | `null` | 可选焦距（像素），需与 `--baseline` 成对提供 |
| `--baseline` | float | `null` | 可选基线（米），需与 `--fx` 成对提供 |
| `--warmup` | int | `3` | 预热次数（不计入耗时） |
| `--runs` | int | `11` | 正式计时次数 |
| `--compare-npy` | Path | `null` | 可选参考 `disparity.npy` 路径，计算数值差异 |
| `--output-json` | Path | `null` | 可选 JSON 报告保存路径 |
| `--dry-run` | flag | `false` | 仅校验参数与模型选择，不加载板端 SDK |

<a id="metrics"></a>
## 指标

| 指标 | 定义 | 测量条件 |
| --- | --- | --- |
| `median_ms` / `median_fps` | 单对图像 `predict()` 端到端中位延迟与帧率 | 预热 3 次后连续 11 次取中位数，含前后处理，不含读图与写盘 |
| `HRT perf` | 纯 BPU 单帧平均推理延迟 | `hrt_model_exec perf --thread_num 1 --frame_count 30` |
| `max_abs_diff` | Python 与 C++ 原图视差图的最大像素绝对误差 | 同一 1280×720 输入对与同一模型文件，单位为像素（px） |

<a id="outputs"></a>
## 输出

脚本默认向 stdout 输出格式化 JSON，指定 `--output-json` 时同步落盘：

```json
{
  "target": "s100",
  "variant": "v3.1",
  "input_resolution": [1280, 720],
  "latency": {
    "runs": 11,
    "median_ms": 98.41,
    "mean_ms": 98.62,
    "p95_ms": 99.10,
    "median_fps": 10.16
  },
  "parity": {
    "max_abs_diff": 0.0,
    "mean_abs_diff": 0.0,
    "rmse": 0.0
  }
}
```

<a id="reference-results"></a>
## 参考结果

以下数据在固定 1280×720 样图（`test_data/{left,right}.png`）、CPU governor 为 `performance` 条件下测得：

| 板卡 | 系统与 SDK 环境 | 版本 | Python 中位延迟 | C++ 中位延迟 | HRT `perf` | Py–C++ `max_abs_diff` |
| --- | --- | --- | --- | --- | --- | --- |
| RDK X5 (8 GB) | Ubuntu 22.04.5, hobot-dnn 3.0.4 / DNN Runtime 1.24.5 | `v2.7`（默认） | 161.89 ms (6.18 FPS) | 114.71 ms (8.72 FPS) | 65.025 ms | 4.578e-5 px |
| RDK S100 | Ubuntu 22.04.5, hobot-dnn 4.0.5 / DNN Runtime 3.13.6 | `v2.4` | 37.56 ms (26.63 FPS) | 28.80 ms (34.72 FPS) | 14.157 ms | 4.578e-5 px |
| RDK S100 | Ubuntu 22.04.5, hobot-dnn 4.0.5 / DNN Runtime 3.13.6 | `v3.1`（默认） | 98.41 ms (10.16 FPS) | 96.34 ms (10.38 FPS) | 89.647 ms | 0 px |
| RDK S600 (64 GB) | RDK OS V5.1.0, hobot-dnn 5.1.0 / DNN Runtime 3.13.6 | `v2.4` | 15.51 ms (64.47 FPS) | 17.53 ms (57.05 FPS) | 6.208 ms | 0 px |
| RDK S600 (64 GB) | RDK OS V5.1.0, hobot-dnn 5.1.0 / DNN Runtime 3.13.6 | `v3.1`（默认） | 69.44 ms (14.40 FPS) | 68.03 ms (14.70 FPS) | 63.198 ms | 0 px |

<a id="boundaries"></a>
## 适用范围

- **覆盖范围**：单对已校正双目图像的端到端推理延迟、纯 BPU 吞吐与 Python/C++ 数值一致性比对。
- **不包含项**：本 Sample 交付官方预编译模型，未内置 KITTI / Middlebury / SceneFlow 等双目公开数据集及 EPE / D1 精度评测脚本；如需开展数据集精度评测，请自行准备带真值视差的已校正双目数据集，并调用 `DStereoEstimator.predict()` 逐对统计误差。
