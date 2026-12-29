[English](README.md) | 简体中文

# SDDF 精度与性能评测

<a id="dataset"></a>
## 评测数据

- **吞吐量** · Runtime 与 C++ 测速均使用内置[猫头鹰样图](../test_data/owl.jpg)。
- **精度与双语言比对** · 下载 [OVCOD-D 测试集](https://modelscope.cn/datasets/yifengzhan/OVCOD-D)。在仓库根目录将 4,354 张图解压到 `images/test/`，标注放在 `annotations/test.json`，按顺序保留类别 ID 0–86。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── benchmark.sh       # Runtime 测速入口
├── perf.py            # Runtime 与 C++ 计时、频率与温度采集
├── evaluate.py        # X5 预测与主机评分
├── profile_onnx.py    # ONNX 参数量与卷积计算量
├── results.yaml       # 各模型指标汇总
└── measurements.json  # 各模型精度、耗时分布与比对数据
```

<a id="environment"></a>
## 运行环境

- **RDK X5** · 准备 [Python 运行环境](../runtime/python/README_cn.md)、[C++ 构建依赖](../runtime/cpp/README_cn.md#dependencies)与 `hrt_model_exec`。
- **评分主机** · 使用 Python 3.10，运行 `python3 -m pip install numpy pycocotools lvis==0.5.3`。

<a id="command"></a>
## 评测命令

### 1. 在 X5 上准备模型

在仓库根目录选择 S 模型，后续板端命令沿用同一终端。换用 M 或 L 时，同步修改尺寸参数和 BIN 文件名。

```bash
S=samples/vision/sddf
bash "$S/model/download.sh" --target x5 --variant s
BIN=$S/model/sddf-s-sf-glu-bpu.bin
```

### 2. 板端测速

先测 Runtime，再构建并测试 C++ 流程。复测时，给 `benchmark.sh` 的第三个参数和 `perf.py --output` 指定新的目录。

```bash
bash "$S/evaluator/benchmark.sh" "$BIN"
cmake -S "$S/runtime/cpp" -B "$S/runtime/cpp/build" -DTARGET_PLATFORM=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build "$S/runtime/cpp/build" -j4
python3 "$S/evaluator/perf.py" "$BIN" --cpp "$S/runtime/cpp/build/sddf"
```

| `perf.py` 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `model` | 必填 | X5 BIN 路径 |
| `--image` | `test_data/owl.jpg` | 每帧复用的图片 |
| `--output` | `sddf-perf` | 各次测速的输出根目录 |
| `--frames` | `200` | 每次测速的总帧数（≥ 2） |
| `--warmup` | `8` | 预热帧数（≥ 2） |
| `--cpp` | — | 指定 `sddf` 可执行文件时测 C++，默认使用 `hrt_model_exec perf` |

`benchmark.sh MODEL.bin [IMAGE] [RESULTS_DIR]` 按顺序传入前三项。S 模型 C++ 单路处理 200 帧约需 15 秒。

### 3. 板端比对与全量预测

[check_board.py](../tests/check_board.py) 将 [reference.cpp](../tests/reference.cpp) 与 C++ 检测器一起编译，默认等距抽取 100 张图（`--count`）。`predict` 对全部 4,354 张图生成预测。

```bash
python3 "$S/tests/check_board.py" --model "$BIN" --images images/test --annotations annotations/test.json --output parity.json
python3 "$S/evaluator/evaluate.py" predict --model "$BIN" --images images/test --annotations annotations/test.json --results predictions.jsonl.gz
```

### 4. 主机评分

将 `predictions.jsonl.gz` 复制到主机仓库根目录，使用相同的标注文件评分。

```bash
python3 samples/vision/sddf/evaluator/evaluate.py score --annotations annotations/test.json --results predictions.jsonl.gz
```

<a id="metrics"></a>
## 评测口径

- **LVIS bbox AP** · PyTorch 与 BIN 使用相同测试集，指标按 0–100 计。AP 取 IoU 阈值 0.50–0.95（步长 0.05）的平均值，AP50 与 AP75 分别采用 0.50 和 0.75。
- **检测框筛选** · 保留分数大于 0.001 的候选框，分类别执行 NMS（IoU 0.7），每张图最多保留 300 个框。
- **Runtime** · `hrt_model_exec perf` 用 1 或 2 个线程提交 NV12 输入，先预热 8 帧，再测量 200 帧。
- **C++** · 每路预热 8 帧，从已解码 BGR 图像开始计时，直到解码和 NMS 完成。单路处理 200 帧，双路各处理 100 帧。FPS 为总帧数除以从统一启动到最后一帧完成的秒数。

<a id="outputs"></a>
## 评测输出

- `predictions.jsonl.gz` 每张图一行。评分命令以 JSON 输出 AP、AP50、AP75。
- `parity.json` 记录同类别框的一对一匹配结果，要求 IoU ≥ 0.99、分数差绝对值 ≤ 0.001。
- `sddf-perf/{runtime1,runtime2,cpp1,cpp2}/` 含 `raw.log`、`result.json`（耗时、频率、温度）。C++ 另存 `frames.csv` 与 `timings.json`。

<a id="reference-results"></a>
## RDK X5 参考结果

RDK OS 3.5.0 · DNN 1.24.5 · HBRT 3.15.55 · BPU 996 MHz · OpenCV 4.5.4（C++，8 线程）

| 尺寸 | 精度 | PyTorch AP | BIN AP | Runtime 单线程 FPS | Runtime 双线程 FPS | C++ 单路 FPS | C++ 双路 FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | INT8 + INT16 | 48.64 | 46.21 | 21.61 | 23.07 | 13.21 | 23.16 |
| M | INT8 + INT16 | 54.61 | 50.76 | 15.30 | 16.01 | 10.57 | 15.94 |
| L | INT8 + INT16 | 57.33 | 56.25 | 10.58 | 10.92 | 7.81 | 10.87 |

下表列出单帧平均延迟与 100 张样图上的 Python/C++ 匹配框数。各阶段耗时分位数、AP 和 SHA-256 见[完整测量数据](measurements.json)，发布指标见[汇总表](results.yaml)。

| 尺寸 | Runtime 单线程 (ms) | Runtime 双线程 (ms) | C++ 单路 (ms) | C++ 双路 (ms) | 匹配框数 / 每种语言的总框数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 46.25 | 86.43 | 75.67 | 86.16 | 20,159 / 20,159 |
| M | 65.32 | 124.59 | 94.57 | 125.15 | 10,285 / 10,285 |
| L | 94.54 | 182.69 | 126.73 | 182.32 | 11,435 / 11,435 |

<a id="boundaries"></a>
## ONNX 统计范围

在安装了 ONNX 的 OpenExplorer 环境中，将导出的 ONNX 放在仓库根目录并执行下方命令。参数量按初始化张量元素数统计，计算量按单张 640 × 640 图像的卷积 MAC × 2 统计。

```bash
python3 samples/vision/sddf/evaluator/profile_onnx.py sddf-s-sf-glu-bpu.onnx
```
