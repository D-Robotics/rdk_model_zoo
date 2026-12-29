[English](README.md) | 简体中文

# XFeat 配对评测

<a id="dataset"></a>
## HPatches 序列

按数据集许可获取 [HPatches 序列](https://github.com/hpatches/hpatches-dataset)，解压至 `$D/hpatches-sequences-release`。

每个 `i_*` 或 `v_*` 目录需要 `1.ppm` 至 `6.ppm` 和 `H_1_2` 至 `H_1_6`。以第一张图为参考，分别与其余五张图配对。

<a id="directory"></a>
## 目录

两阶段都使用 `evaluate.py`，采集文件放在仓库外。

<a id="environment"></a>
## 环境

- **板端采集**　使用带 `hbm_runtime` 的 RDK OS，X5 配套 DNN 1.24.5，S 系列配套 DNN/UCP 3.13.6。
- **两端依赖**　Python 3.10+、NumPy 1.23+ 和 OpenCV 4.6+。
- **主机打分**　另需 ONNX Runtime。MNN 匹配时间随 `--max-kpts` 呈平方增长。

```bash
python3 -m pip install onnxruntime numpy opencv-python-headless
```

<a id="command"></a>
## 命令

在 S100 仓库根目录准备对应的 ONNX 和编译文件，采集到新路径。

```bash
export D="$HOME/xfeat-work"
args=(--dataset "$D/hpatches-sequences-release" --target s100 --model-path "$D/s100/compiled/xfeat_s100.hbm" --onnx "$D/export17/model.onnx" --capture "$D/features.npz")
python3 -m samples.vision.xfeat.evaluator.evaluate capture "${args[@]}"
```

将采集文件及相同输入复制到主机。在 Bash 中重设上面两行变量，从可信渠道输入采集时打印的 SHA-256。

```bash
read -r HASH
python3 -m samples.vision.xfeat.evaluator.evaluate score "${args[@]}" --sha256 "$HASH" > "$D/scores.json"
```

`capture` 和 `score` 需使用相同的匹配参数，默认值与运行时一致。

- `--max-kpts` 限制每张图的特征点数，默认 `1024`。
- `--min-cossim` 指定余弦相似度下限，默认 `0.82`。
- `--ransac-thresh` 指定目标图重投影误差容限，默认 `3.0` 像素。

<a id="metrics"></a>
## 指标

各指标对图像对取平均，分母为零时该对得分为零。

- **MHA@1/3/5px** 统计四角平均投影误差不超过相应阈值的图像对比例。拟合失败计零。
- **Repeatability** 将双向投影后 3 像素内有邻点的共视点数相加，再除以两图共视点总数。
- **Matching Score** 将目标图投影误差不超过 3 像素的共视 MNN 对数除以两图共视点数中的较小值。

<a id="outputs"></a>
## 输出

NPZ 保存稀疏特征和元数据。JSON 给出对数、哈希与 FP32 和板端指标比例。修改图像、标注、模型或匹配参数会导致校验失败。

<a id="reference-results"></a>
## 参考结果

### 单图特征提取吞吐量

输入尺寸为 640×480。×1 和 ×2 分别表示单路和双路，单位为 FPS。两项测试均不含双图匹配。

- **Runtime** 使用 `hrt_model_exec perf`，每种并发度测量 1000 帧。
- **C++** 从内存中的 BGR 图像开始，计时至输出关键点和描述子。使用全部在线 CPU 线程，每路预热 20 帧，再计时 500 帧。双路总吞吐量按两路总帧数除以共同经过的时间计算。

| Target | Runtime FPS ×1 | Runtime FPS ×2 | C++ FPS ×1 | C++ FPS ×2 |
|---|---:|---:|---:|---:|
| x5 | 124.82 | 160.24 | 12.05 | 23.16 |
| s100 | 747.33 | 956.97 | 51.07 | 94.17 |
| s100p | 988.53 | 1313.06 | 66.74 | 123.69 |
| s600 | 793.35 | 1332.68 | 66.18 | 124.95 |

### HPatches 匹配精度

HPatches 全量 116 个序列，696 张图，580 对。使用相同的 NV12 输入，最多 1024 点，余弦阈值 0.82，RANSAC 阈值 3 px。指标按图像对平均。

| Target | MHA@1px | MHA@3px | MHA@5px | Repeatability | Matching Score |
|---|---:|---:|---:|---:|---:|
| FP32 ONNX | 25.86% | 54.31% | 70.00% | 31.09% | 25.45% |
| x5 | 26.72% | 54.83% | 69.66% | 30.75% | 25.05% |
| s100 | 27.41% | 54.14% | 69.31% | 30.93% | 25.27% |
| s100p | 27.41% | 54.14% | 69.31% | 30.93% | 25.27% |
| s600 | 26.38% | 56.21% | 71.21% | 30.96% | 25.29% |

<a id="boundaries"></a>
## 评测边界

FP32 模拟 NV12 编码，硬件颜色舍入可能不同。比较平面对齐精度时，请同时记录序列范围、编译选项和 SDK 版本。
