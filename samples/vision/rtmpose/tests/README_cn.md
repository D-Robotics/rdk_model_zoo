[English](README.md) | 简体中文

# RTMPose 主机测试

<a id="overview"></a>
## 离线回归

仓库根使用 Python 3.10+、NumPy、ONNX、ONNX Runtime、PyYAML、OpenCV 及开发头文件、CMake 3.16+、GCC 11+。`test_conversion.py` 检验精度配置，`test_download.py` 检验 S 系列模型下载链接与 SHA-256 校验，`test_pose.py` 和 `test_evaluator.py` 检验几何、绑定与评测。`test_native.py` 使用 `fake_sdk/` 构建四平台并运行 CTest，`native.cpp` 统计资源，`parity.py` 逐项比对 float32。`TMPDIR` 指向仓库外临时目录。

```bash
python3 -m unittest discover -s samples/vision/rtmpose/tests -v
python3 utils/tools/sample_contract/check.py --sample samples/vision/rtmpose --rule-set strict --parser-mode import
```

<a id="performance"></a>
## 板端性能

在目标板的仓库根执行，使用对应的模型路径和板型。X5 每次计时前检查所有 CPU 策略均为 performance。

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

Runtime 使用 SDK 性能工具。C++ 每路独立会话，OpenCV 使用全部在线 CPU，每路预热 20 次再测 500 帧。FRAME 每行依次为流编号以及预处理、推理、解码和总耗时（毫秒）。BENCH 依次输出流数、每路帧数、预热次数、OpenCV 线程数和共同墙钟毫秒数。吞吐包含结果核对。计时不含文件读写、图像解码和绘制。人体和全身使用上述公交图，手部使用 OneHand10K 的 [33.jpg](https://raw.githubusercontent.com/open-mmlab/mmpose/v1.3.2/tests/data/onehand10k/33.jpg) 和框 61,154,95,222。下表为 X5 DNN 1.24.5 和 S UCP 3.13.6 单路 / 双路总 FPS。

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
