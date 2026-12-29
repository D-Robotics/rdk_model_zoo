[English](README.md) | 简体中文

# ByteTrack

<a id="overview"></a>
## 算法与来源

ByteTrack 通过关联高置信度和低置信度检测框，在视频帧之间跟踪目标。恢复低分检测有助于在行人被遮挡时保持身份连续。本示例组合 YOLOv5 行人检测器与 CPU BYTETracker。

参考：[ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864).

<a id="directory"></a>
## 目录结构

```text
bytetrack/
├── conversion/  # 导出与量化配置
├── evaluator/  # 评估程序与指标
├── model/  # 模型文件与下载脚本
├── runtime/  # 推理程序
├── test_data/  # 示例输入
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
└── requirements-host.txt  # Python 依赖
```

<a id="support-matrix"></a>
## 支持矩阵

| 目标 | 变体 | Python | C++ | 说明 |
|---|---|---|---|---|
| S100 | YOLOv5x 672 | 支持 | 支持 | 对应板卡 HBM |
| S100P | YOLOv5x 672 | 支持 | 支持 | 无已发布 HBM，需按转换指南本地编译（nash-m） |
| S600 | YOLOv5x 672 | 支持 | 支持 | 对应板卡 HBM |
| X5 | YOLOv5 640，默认 n-v7.0 | 支持 | 支持 | 复用 X5 YOLOv5 `.bin` 模型 |

每路视频使用一个 `ByteTrackTask` 实例，并按视频顺序逐帧处理。切换视频时，调用 `reset()` 清空已有轨迹，帧号从头开始；新目标的 ID 继续递增。

<a id="prerequisites"></a>
## 环境前提

需要 Python 3、NumPy、SciPy、OpenCV、`lap==0.5.12` 和 `cython-bbox==0.1.5`。X5 使用系统镜像提供的 `hbm_runtime` 和 640×640 packed-NV12 `.bin` 模型；S 系列使用 `hbm_runtime` 和 672×672 split-NV12 `.hbm` 模型。准备依赖：

```bash
python3 -m pip install -r samples/vision/bytetrack/requirements-host.txt
```

<a id="quickstart"></a>
## 快速体验

在仓库根目录准备 X5 模型和输入视频，然后运行：

```bash
python3 -m samples.vision.bytetrack.model.download --target x5 --variant n-v7.0
curl -fL 'https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_s100/ByteTrack/track_test.mp4' \
  -o samples/vision/bytetrack/test_data/track_test.mp4
python3 -m samples.vision.bytetrack.runtime.python.main \
  --target x5 --variant n-v7.0 \
  --input samples/vision/bytetrack/test_data/track_test.mp4 \
  --output samples/vision/bytetrack/test_data/result_x5.mp4 \
  --records samples/vision/bytetrack/test_data/result_x5.jsonl
```

`--variant` 支持 `n-v7.0`、`s-v7.0`、`m-v7.0`、`l-v7.0`、`x-v7.0`，以及 `s-v2.0`、`m-v2.0`、`l-v2.0`、`x-v2.0`。下载和运行时选择同一个变体。

S100 使用以下命令：

```bash
python3 -m samples.vision.bytetrack.model.download --target s100 \
  --output-dir samples/vision/bytetrack/model
curl -L 'https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_s100/ByteTrack/track_test.mp4' \
  -o samples/vision/bytetrack/test_data/track_test.mp4
python3 -m samples.vision.bytetrack.runtime.python.main \
  --target s100 --asset-id s:bytetrack:s100/yolov5x_672x672_nv12.hbm \
  --model-path samples/vision/bytetrack/model/s100/yolov5x_672x672_nv12.hbm \
  --input samples/vision/bytetrack/test_data/track_test.mp4 \
  --output samples/vision/bytetrack/test_data/result_unified.mp4 \
  --records samples/vision/bytetrack/test_data/result_unified.jsonl
```

公开 `track_test.mp4` 的记录 SHA-256 为 `4bbe5bf11fe8967b28a900fd2add4949aba89b62076eaa03d0c55cdf7dd41397`；需要校验完整性时执行 `sha256sum track_test.mp4`（macOS：`shasum -a 256 track_test.mp4`）。成功推理会写出可解码 MP4 和可选逐帧 JSONL，打印帧数并退出 `0`。

<a id="expected-results"></a>
## 预期结果

结果视频会显示行人检测框和目标 ID。每帧的轨迹记录包含目标 ID（`track_id`）、原图坐标（`tlbr`）、置信度（`score`）和帧号。没有检测到行人时，程序仍更新已有轨迹。

行人漏检时，可调低 `--score-thres`；目标短暂遮挡后 ID 容易变化时，可增加 `--track-buffer`。完整参数说明见 [Python 运行说明](runtime/python/README_cn.md#parameters)。

检测器保留 COCO `person` 类别 `0`。BYTETracker 先关联高分框，再用 IoU 将剩余轨迹与低分框关联；只有未匹配的高分框会初始化新轨迹。

![ByteTrack 检测示例条带](test_data/readme_img/image1.png)
![(a)/(b)/(c) 三行关联示意](test_data/readme_img/image.png)

<a id="entry-points"></a>
## 入口索引

- [`model/README_cn.md`](./model/README_cn.md)：X5 BIN、S 系列 HBM 与模型准备。
- [`runtime/python/README_cn.md`](./runtime/python/README_cn.md)：Python 接口与命令行参数。
- [`runtime/cpp/README_cn.md`](./runtime/cpp/README_cn.md)：X5/S100/S100P/S600 的 C++ 视频跟踪、主机检测回放、CPU 跟踪接口与线程配置。
- [`conversion/README_cn.md`](./conversion/README_cn.md)：YOLOv5 导出与编译。
- [`evaluator/README_cn.md`](./evaluator/README_cn.md)：评测命令、输出与对照说明。

<a id="historical-performance"></a>
## 性能与资源占用

X5 多人跟踪可使用 [C++ Runtime](runtime/cpp/README_cn.md#x5-cpu-performance)：100 人档单线程平均约 1.91 ms，30 FPS 约占一个 CPU 核心的 5.7%。默认采用单线程，多路应用优先并行独立视频流。检测模型在 BPU 上执行，轨迹预测和关联在 CPU 上执行。

[X5 与 S100 的 Python 跟踪和视频处理耗时](evaluator/README_cn.md#python-performance)列出了各人数档位的延迟、CPU 占用与内存用量。

### CPU 与 BPU 分工

本示例在 BPU 上运行 YOLOv5 检测，在 CPU 上完成轨迹预测和目标关联。

多人或多路视频可使用 [C++ 运行程序](runtime/cpp/README_cn.md)。每路视频创建独立的跟踪器，默认使用 `--threads 1`。只需要轨迹记录时，C++ 命令省略 `--output` 即可关闭画框和视频编码。

<a id="license"></a>
## 许可

仓库脚本采用 Apache-2.0 许可。ByteTrack 跟踪源码及模型权重遵循各自的上游许可。`runtime/python/tracker_backend/` 跟踪源码来自上游 [ByteTrack 项目](https://github.com/ifzhang/ByteTrack)，保留原源码版权声明。
