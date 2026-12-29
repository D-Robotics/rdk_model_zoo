[English](README.md) | 简体中文

# ByteTrack 评估器

<a id="dataset"></a>
## 数据集

本工具比较同一模型、同一视频在两种实现下的检测和跟踪输出。输入视频可按 [快速体验](../README_cn.md#quickstart) 下载，也可以使用自己的视频。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── source_reference.py  # 加载固定版本的参考检测器
├── capture.py  # 记录逐帧推理与跟踪输出
└── compare.py  # 比较两次运行结果
```

<a id="environment"></a>
## 环境

在 S 系列板卡上准备 HBM 模型和视频，安装 `hbm_runtime`、OpenCV、NumPy、SciPy、`lap==0.5.12` 和 `cython-bbox==0.1.5`。

<a id="command"></a>
## 评估命令

准备模型和视频后，在仓库根目录执行。`--output-dir` 请使用尚未存在的目录：

```bash
python3 samples/vision/bytetrack/evaluator/compare.py \
  --target s100 \
  --asset-id s:bytetrack:s100/yolov5x_672x672_nv12.hbm \
  --model-path samples/vision/bytetrack/model/s100/yolov5x_672x672_nv12.hbm \
  --input samples/vision/bytetrack/test_data/track_test.mp4 \
  --output-dir /tmp/bytetrack-comparison \
  --max-frames 30
```

工具分别运行当前实现（`unified`）和原始 S 系列实现（`legacy`）。原始实现从 Git 历史读取，使用浅克隆时先获取对应提交：

```bash
git fetch origin d2d2a4e0a898697bdfe5f68a9740a8c7d7cad57d
```

运行结果分别保存到 `unified/` 和 `legacy/`，对比结果写入 `comparison.json`。全部项目一致时退出码为 `0`。

<a id="metrics"></a>
## 指标

比较项目和容差：

| 项目 | 要求 |
|---|---|
| 输入帧、模型输入、目标 ID | 完全一致 |
| 模型输出 | 形状和数据类型一致，`rtol=0, atol=1e-5` |
| 轨迹框坐标 | `atol=1e-4` |
| 轨迹置信度 | `atol=1e-5` |

比较包含没有检测结果的帧。NaN 或无穷值会记为错误。

<a id="outputs"></a>
## 输出

每次运行保存 `.npy` 格式的帧图像、模型输入和输出，以及 `capture.json` 中的轨迹、模型和视频信息。`comparison.json` 汇总比较结果；出错时保留错误日志。

<a id="reference-results"></a>
## 参考结果

| 参考 | 条件 | 数值 | 来源 |
|---|---|---:|---|
| ByteTrack 论文 MOTA | MOT17 test / V100 | 80.3 | 论文 |
| ByteTrack 论文 IDF1 | MOT17 test / V100 | 77.3 | 论文 |
| ByteTrack 论文吞吐 | V100 GPU | about 30 FPS | 论文 |

<a id="python-performance"></a>
### 跟踪计算

以下为 2026-10-12 的板端运行数据，仅统计 `BYTETracker.update`。每档使用相同的合成人员运动序列，包含低分检测、遮挡及空帧；预热 100 帧后记录 1200 帧，重复两轮。人数列为生成上限，活跃轨迹列为输出均值。延迟统计合并两轮数据。

| 板卡 | 人数上限 | 平均活跃轨迹 | 平均 / P95 延迟（ms） | CPU 时间（ms/帧） | 30 FPS 单核预算 | 60 FPS 单核预算 |
|---|---:|---:|---:|---:|---:|---:|
| X5 | 5 | 4.6 | 4.46 / 5.29 | 4.43 | 13.3% | 26.6% |
| X5 | 20 | 18.2 | 12.91 / 14.50 | 12.86 | 38.6% | 77.2% |
| X5 | 50 | 44.6 | 30.12 / 33.93 | 30.02 | 90.1% | 180.1% |
| X5 | 100 | 90.7 | 60.51 / 68.04 | 60.34 | 181.0% | 362.0% |
| S100 | 5 | 4.6 | 1.47 / 1.72 | 1.46 | 4.4% | 8.7% |
| S100 | 20 | 18.2 | 3.60 / 4.00 | 3.57 | 10.7% | 21.4% |
| S100 | 50 | 44.6 | 7.63 / 8.64 | 7.58 | 22.7% | 45.5% |
| S100 | 100 | 90.7 | 14.71 / 16.45 | 14.63 | 43.9% | 87.8% |

单核预算 = CPU 毫秒/帧 × FPS ÷ 10，100% 表示占满一个 CPU 核心。超过 100% 时，该配置达不到指定帧率。X5 和 S100 的整机占比分别为单核预算除以 8 和 6。

运行环境：Ubuntu 22.04、Python 3.10.12、NumPy 1.26.4、lap 0.5.13、cython-bbox 0.1.5，BLAS/OpenMP 线程数为 1。X5 使用 SciPy 1.10.1，S100 使用 1.15.3。CPU 频率上限均为 1.5 GHz，采用系统默认调频；S100 部分采样为 1.125 GHz，运行时有后台负载。

跟踪进程内存（RSS）：X5 约 49–63 MiB，S100 约 69–85 MiB，包含 Python 解释器、依赖库、输入序列和计时记录。加载这些内容后的初始占用分别为 46.8 MiB 和 68.9 MiB；各人数档位在同一进程中依次运行。

### 视频处理链路

输入为本 Sample 的 `track_test.mp4`，1280×720、30 FPS。每轮预热 30 帧后处理 300 帧，共两轮；下表为两轮平均耗时。使用默认检测与跟踪阈值，OpenCV `mp4v` 编码并写入结果视频。

| 阶段 | X5：YOLOv5n v7.0 640（ms/帧） | S100：YOLOv5x 672（ms/帧） |
|---|---:|---:|
| 视频解码 | 7.99 | 2.92 |
| 检测预处理 | 2.52 | 2.59 |
| 模型 Runtime 调用 | 22.28 | 24.05 |
| 检测后处理 | 19.55 | 36.78 |
| 行人筛选与跟踪更新 | 6.60 | 3.01 |
| 画框 | 2.50 | 1.36 |
| 视频编码与写入 | 70.56 | 21.31 |
| 合计 | 132.02 | 92.03 |

X5 和 S100 的平均活跃轨迹分别为 5.72 和 10.94，使用的检测模型如表头所示。包含视频输出时，处理速度分别约为 7.5 FPS 和 10.8 FPS。

进程 CPU 占用分别约为单核的 125% 和 104%，折算整机占比为 15.7% 和 17.4%。CPU 占用包含编码器收尾，表中分段耗时统计逐帧处理。处理帧期间的 RSS 峰值分别为 146.9 MiB 和 163.9 MiB，进程全程峰值为 146.9 MiB 和 191.6 MiB，包含检测、跟踪及视频读写。

X5 使用 HBRT 3.15.55.0，模型构建版本为 3.15.54.0；S100 使用 UCP 3.13.6。模型与 SDK 版本会影响运行表现。

### 参考跟踪效果

以下为 ByteTrack 在 MOT17 两段视频上的跟踪效果：

![MOT17-01-SDP](../test_data/readme_img/MOT17-01-SDP.gif)

MOT17-01-SDP。

![MOT17-07-SDP](../test_data/readme_img/MOT17-07-SDP.gif)

MOT17-07-SDP。

### 跟踪参数

- `--score-thres`（默认 `0.25`）：检测置信度阈值。行人漏检时可调低。
- `--track-thresh`（默认 `0.3`）：高分检测阈值。高分框先与已有轨迹匹配，分数在 `0.1` 和该阈值之间的框用于第二轮匹配。未匹配框的分数达到 `track_thresh + 0.1` 时，可以创建新轨迹。
- `--match-thresh`（默认 `0.8`）：第一轮匹配的最大代价。调大可接受重叠较少的框；调小要求框更接近。默认结合 IoU 和检测置信度，`--mot20` 改为只使用 IoU。第二轮匹配的代价上限为 `0.5`。
- `--track-buffer`（默认 `60`）：丢失目标后保留轨迹的时长，以 30 FPS 下的帧数表示。实际帧数按 `--frame-rate`（默认 `30`）缩放。

本示例跟踪 COCO 行人类别（类别编号 `0`）。扩展到多类别时，可为每个类别创建独立跟踪器。

<a id="boundaries"></a>
## 适用范围

两次运行使用同一板卡上的同一份模型和视频。工具比较输出一致性，不计算 MOTA、IDF1 等数据集精度指标。
