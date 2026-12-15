[English](README.md) | 简体中文

# SDDF 精度与速度评测

<a id="dataset"></a>
## 数据集

准备 [OVCOD-D](https://modelscope.cn/datasets/yifengzhan/OVCOD-D) 的 4,354 张测试图，放到 `images/test`，标注为 `annotations/test.json`，类别 ID 为 0–86。

<a id="directory"></a>
## 目录结构

`evaluate.py` 生成预测并评分，`benchmark.sh` 测吞吐量，`results.yaml` 保存板端实测指标。

<a id="environment"></a>
## 运行环境

X5 端准备 [Python 推理环境](../runtime/python/README_cn.md) 和 `hrt_model_exec`。主机用 Python 3.10、NumPy、pycocotools 和 `lvis==0.5.3`。

<a id="command"></a>
## 运行命令

在板端仓库根目录执行。测速脚本依次接收 BIN、图片（默认猫头鹰样图）和日志目录（默认 `sddf-perf`）。

```bash
S=samples/vision/sddf
BIN=$S/model/sddf-s-sf-glu-bpu.bin
bash "$S/evaluator/benchmark.sh" "$BIN"
cmake -S "$S/runtime/cpp" -B "$S/runtime/cpp/build" -DTARGET_PLATFORM=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build "$S/runtime/cpp/build" -j4
python3 "$S/evaluator/perf.py" "$BIN" --cpp "$S/runtime/cpp/build/sddf"
python3 "$S/tests/check_board.py" --model "$BIN" --images images/test --annotations annotations/test.json --output parity.json
python3 "$S/evaluator/evaluate.py" predict --model "$BIN" --images images/test --annotations annotations/test.json --results predictions.jsonl.gz
```

将预测文件复制到开发机，用相同的标注评分。

```bash
python3 samples/vision/sddf/evaluator/evaluate.py score --annotations annotations/test.json --results predictions.jsonl.gz
```

<a id="metrics"></a>
## 评测口径

精度用 OVCOD-D 的 4,354 张测试图计算 LVIS bbox AP，满分 100。原始分数阈值 0.001，分类别 NMS IoU 阈值 0.7，每张图最多 300 个框。板端与 PyTorch 使用相同测试集。

测速使用仓库内的猫头鹰样图。Runtime 先用 8 帧预热，再用 `hrt_model_exec perf` 提交 200 帧 NV12。C++ 每路预热 8 帧，从已解码的 BGR 图像开始计时，到检测结果可用为止。双路各完成 100 帧，FPS 按总帧数除以共同墙钟时间计算。两种模式独立测量。

<a id="outputs"></a>
## 评测输出

`predictions.jsonl.gz` 每张图一行，评分输出 AP、AP50、AP75。`sddf-perf/` 下的 runtime1、runtime2、cpp1、cpp2 分别保存测量值和环境记录，C++ 另有逐帧 CSV。复测时指定新的输出目录。`check_board.py` 等距抽取 100 张图，对同类别、IoU ≥ 0.99 且分数差 ≤ 0.001 的框做一对一匹配。

<a id="reference-results"></a>
## RDK X5 实测

RDK OS 3.5.0 · DNN 1.24.5 · HBRT 3.15.55 · BPU 996 MHz · OpenCV 4.5.4（C++，8 线程）

| 尺寸 | 精度 | PyTorch AP | BIN AP | Runtime 单路 FPS | Runtime 双路 FPS | C++ 单路 FPS | C++ 双路 FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | INT8 + INT16 | 48.64 | 46.21 | 21.61 | 23.07 | 13.21 | 23.16 |
| M | INT8 + INT16 | 54.61 | 50.76 | 15.30 | 16.01 | 10.57 | 15.94 |
| L | INT8 + INT16 | 57.33 | 56.25 | 10.58 | 10.92 | 7.81 | 10.87 |

<a id="boundaries"></a>
## 指标说明

[完整测量数据](measurements.json)包含三个混合精度模型的 SHA-256、AP、分阶段耗时和百分位数。混合精度 S/M/L 各抽测 100 张图，20,159、10,285、11,435 个框全部匹配。参数量按导出的 ONNX 初始化张量元素统计，计算量按 640 × 640 单图卷积 MAC × 2 统计。使用 OpenExplorer 环境中的 ONNX 运行下方命令。

```bash
python3 samples/vision/sddf/evaluator/profile_onnx.py sddf-s-sf-glu-bpu.onnx
```
