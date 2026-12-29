[English](README.md) | 简体中文

# HobotMot 评估说明

<a id="dataset"></a>
## 数据集

- **内置回放序列**：`../test_data/detections.jsonl`（72 帧、40 ms 时间步长、960×544），涵盖多类别跟踪、空帧、低分干扰框和轨迹消失回收。
- **自定义或 MOTChallenge 序列**：将检测框逐帧整理为时间戳严格递增的 JSONL 文件，通过 `--input` 传入。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md        # 英文评估说明
├── README_cn.md     # 中文评估说明
└── benchmark.py     # 基于 JSONL 序列的 CPU 延迟与吞吐测速脚本
```

<a id="environment"></a>
## 环境

- **运行位置**：构建 `runtime/cpp/build/libhobot_mot_capi.so` 后的 RDK X5 / S100 / S100P / S600 板端（`--dry-run` 可在任意主机执行）。
- **额外依赖**：仅需 Python 标准库与已构建的 HobotMot 共享库。
- **复用模块**：复用 `runtime/python/track.py`（`HobotMotTracker`）与 `runtime/python/cli.py`（`load_frame_records`）。

<a id="command"></a>
## 评估命令

在目标板卡完成 `runtime/cpp` 构建后，于 `samples/vision/hobot_mot` 目录执行：

```bash
# 在内置 72 帧序列上测量 CPU 跟踪延迟
python3 evaluator/benchmark.py --rounds 20 --warmup 2 --output mot_bench.json

# 在同一序列上校验 Python 与 C++ 输出逐帧一致
./runtime/cpp/run.sh --output cpp_results.json
./runtime/python/run.sh --output py_results.json
python3 tests/compare_results.py cpp_results.json py_results.json
```

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--input` | 路径 | `test_data/detections.jsonl` | 输入检测框 JSONL 序列 |
| `--config` | 路径 | `model/configs/iou2.json` | 跟踪器配置文件（`iou2.json` 或 `iou2_kalman.json`） |
| `--rounds` | 整数 | `20` | 计时的完整序列回放轮数 |
| `--warmup` | 整数 | `2` | 计时前的预热轮数 |
| `--native-lib` | 路径 | `null` | 显式指定 `libhobot_mot_capi.so` 路径 |
| `--output` | 路径 | `null` | 可选，保存测速 JSON 的输出路径 |
| `--dry-run` | 开关 | `false` | 仅校验输入配置，不加载原生库 |

<a id="metrics"></a>
## 指标

| 指标 | 定义 | 条件 |
| --- | --- | --- |
| `mean_ms` / `p95_ms` | 单帧 CPU 跟踪平均与 P95 耗时（ms） | 预热 `--warmup` 轮后统计 `--rounds` 轮 72 帧序列 |
| `throughput_fps` | `1000 / mean_ms` 跟踪帧率 | 单路同步调用 `HobotMotTracker.predict()` |
| Python/C++ 一致性 | `track_id`、`bbox`、`score`、`state`、`disappeared` 逐项一致 | 同一 JSONL 与配置，经 `tests/compare_results.py` 校验 |

<a id="outputs"></a>
## 输出

`benchmark.py` 向标准输出打印 JSON 汇总，传入 `--output` 时同步写入文件：

```json
{"frames_per_round": 72, "rounds": 20, "total_frames": 1440, "mean_ms": 0.0, "p95_ms": 0.0, "throughput_fps": 0.0}
```

<a id="reference-results"></a>
## 参考结果

HobotMot 运行于 ARM64 CPU，实际延迟取决于目标板卡 CPU 频率与单帧检测框数量。在目标 RDK 板卡（X5 / S100 / S100P / S600）上执行 `python3 evaluator/benchmark.py` 即可获取实测 `mean_ms`、`p95_ms` 与 `throughput_fps`，并通过 `tests/compare_results.py` 验证 Python 与 C++ 输出一致。

<a id="boundaries"></a>
## 适用范围

- 支持在任意合法检测 JSONL 序列上执行 CPU 延迟测速与 Python/C++ 输出一致性比对。
- 如需在 MOT17 / MOT20 等公开数据集上计算 MOTA / IDF1 / HOTA，请将输出 JSON 转为 MOTChallenge 文本格式后使用 `TrackEval` 或 `py-motmetrics` 评分。
