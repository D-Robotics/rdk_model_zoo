[English](README.md) | 简体中文

# Faster R-CNN 行人跟踪延迟

<a id="dataset"></a>
## 输入视频

参考片段含连续 30 帧 1280×720 画面，每帧约有 7–9 条活动轨迹。请自备相近场景的 1280×720 行人视频，用 FFmpeg 截取前 30 帧。以下命令均在 `samples/vision/fasterrcnn/` 执行。

```bash
ffmpeg -i /path/to/people.mp4 -frames:v 30 -an test_data/people.mp4
```

<a id="directory"></a>
## 目录结构

- `benchmark.py` 调用所选推理程序并关闭视频编码。
- `README.md` 和 `README_cn.md` 说明计时方法和参考结果。
- `../test_data/people.mp4` 为自备视频。

<a id="environment"></a>
## 环境

主机预览命令需要 Python 3.10 或更高版本。测速前将视频和[发布模型对](../model/README_cn.md#preparation)复制到目标板卡。

- Python 测速先安装[行人跟踪依赖](../runtime/python/README_cn.md#environment)。
- C++ 需要 [OpenCV 和板端 SDK](../runtime/cpp/README_cn.md#dependencies)、CMake 3.16 或更高版本以及 C++17 编译器。
- 参考环境中，X5 使用 DNN 1.24.5，S100、S100P 和 S600 使用 DNN/UCP 3.13.6 和 HBRT 4.7.5。

<a id="command"></a>
## 测速命令

在主机上预览命令，无需加载模型或打开视频。

```bash
python3 evaluator/benchmark.py --dry-run --target x5
```

在 X5 上分别运行两套程序。其他板卡将所有 `x5` 替换为 `s100`、`s100p` 或 `s600`。模型下载需要联网并安装 PyYAML 6.0.3，已准备模型时可跳过下载。

```bash
python3 model/download.py --target x5
python3 evaluator/benchmark.py --target x5 --video test_data/people.mp4
cmake -S runtime/cpp -B runtime/cpp/build/x5 -DRDK_TARGET=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/cpp/build/x5 -j2
python3 evaluator/benchmark.py --target x5 --runtime cpp --video test_data/people.mp4
```

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | 字符串 | 预览全部 | 测速必填，可选 `x5`、`s100`、`s100p`、`s600`。 |
| `--runtime` | 字符串 | `python` | 选择 `python` 或 `runtime/cpp/build/<target>/` 中的 `cpp` 程序。 |
| `--video` | 路径 | `test_data/people.mp4` | 按帧顺序读取的视频。 |
| `--threads` | 整数 | 1 | OpenCV 转换和缩放线程数，可选 1、2、4。 |
| `--dry-run` | 开关 | 关闭 | 输出 JSON 命令数组后退出。 |

按下表估算，30 帧的 Python 预测约需 8–65 秒，C++ 约需 1–7 秒。初始化和视频解码另计。

<a id="metrics"></a>
## 指标

两套程序均使用 `--no-encode`，按顺序处理整个视频一次。下列指标均为每帧平均耗时，单位是毫秒，计时范围排除视频解码和编码。

- `predict_ms_mean` 包含前处理、PartA、CPU 候选区域选择和 RoIAlign、PartB、检测框解码、NMS 和行人跟踪。
- `tracker_ms_mean` 仅统计 CPU 轨迹关联，已计入 `predict` 耗时。

<a id="outputs"></a>
## 输出

程序在标准输出打印 JSON。核对 `frames` 是否与视频帧数一致，用 `tracks_total` 除以 `frames` 可得每帧平均活动轨迹数。报告还包含两个模型的哈希和上述计时字段。关闭编码时 `result_path` 为 null。

<a id="reference-results"></a>
## 参考结果

[已发布的 Faster R-CNN 测速数据](https://github.com/D-Robotics/rdk_model_zoo/blob/d7531c43ae710c28915d0d3af47ff27486b9399c/samples/vision/fasterrcnn/README_cn.md#expected-results)采用以下配置。

使用 [MobileNetV3-Large-320-FPN 模型对](../model/frcnn_mbv3_320.json)，输入画布为 320×320，候选区域上限为 150。

上述 30 帧片段使用 `--threads 1 --no-encode`。同一片段在 OpenCV 线程数为 2 和 4 时的整体预测耗时与单线程接近。

| Board | Python predict (ms/frame) | C++ predict (ms/frame) | Python tracker (ms/frame) | C++ tracker (ms/frame) |
| --- | ---: | ---: | ---: | ---: |
| X5 8 GB | 2168.65 | 218.74 | 6.57 | 0.157 |
| S100 | 483.81 | 44.71 | 2.10 | 0.041 |
| S100P | 387.14 | 33.79 | 1.67 | 0.034 |
| S600 64 GB | 259.27 | 32.56 | 1.51 | 0.033 |

<a id="boundaries"></a>
## 适用范围

比较时请使用相同的视频、模型哈希、SDK 和线程数，保留检测器和跟踪器的默认参数。本方法测量单路行人跟踪延迟。评估检测精度或轨迹身份一致性需要带标注的数据集。
