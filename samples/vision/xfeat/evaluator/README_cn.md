[English](README.md) | 简体中文

# XFeat 配对评测

<a id="dataset"></a>
## HPatches 序列

按数据集许可获取 [HPatches 序列](https://github.com/hpatches/hpatches-dataset)，解压至 `$D/hpatches-sequences-release`。每个 i_* 或 v_* 目录需有 1.ppm 至 6.ppm 以及 H_1_2 至 H_1_6。每个目录评测全部五个参考图像对。

<a id="directory"></a>
## 目录

两阶段都使用 `evaluate.py`，采集文件放在仓库外。

<a id="environment"></a>
## 环境

使用带板端专用 `hbm_runtime` 的兼容 RDK OS 镜像，X5 配套 DNN 1.24.5，S 系列配套 DNN/UCP 3.13.6。使用 Python 3.10+、NumPy 1.23+ 和 OpenCV 4.6+。打分主机安装 ONNX Runtime。MNN 时间开销随 `--max-kpts` 呈平方增长。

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

`capture` 与 `score` 还支持与运行时一致的可选匹配参数：`--max-kpts`（默认 `1024`）、`--min-cossim`（默认 `0.82`）与 `--ransac-thresh`（默认 `3.0`）。

<a id="metrics"></a>
## 指标

逐对取平均。MHA@1/3/5px 统计四角平均投影误差不超过阈值的比例，拟合失败计零。Repeatability 为双向投影后 3 像素内有邻点的共视点数之和除以两图共视点总数。Matching Score 为目标图误差不超过 3 像素的共视 MNN 对数除以较小的共视点数。分母为空时计零。

<a id="outputs"></a>
## 输出

NPZ 保存稀疏特征和元数据。JSON 给出对数、哈希与 FP32 和板端指标比例。修改图像、标注、模型或匹配参数会导致校验失败。

<a id="reference-results"></a>
## 参考结果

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

FP32 模拟 NV12 编码，硬件颜色舍入可能不同。仅评估平面对齐，不估计轨迹。报告中同时记录序列范围、编译选项和 SDK 版本。
