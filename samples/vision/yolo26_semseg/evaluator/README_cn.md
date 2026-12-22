[English](README.md) | 简体中文

# YOLO26 SemSeg · ADE20K

<a id="dataset"></a>
## 数据集与输入身份

从 [ADE20K 官方挑战赛页面](https://ade20k.csail.mit.edu/) 获取 ADEChallengeData2016.zip，在数据主机解压并核对划分。

```bash
unzip ADEChallengeData2016.zip -d /data
ROOT=/data/ADEChallengeData2016
set -- "$ROOT"/images/validation/*.jpg
test "$#" -eq 2000 || exit 1
for f do
  id=$(basename "$f" .jpg)
  test -f "$ROOT/annotations/validation/$id.png" || exit 1
done
```

使用 ADEChallengeData2016 官方验证集，含 2,000 张 images/validation/*.jpg 及对应的 annotations/validation/*.png。

<a id="directory"></a>
## 目录结构

eval_ade20k.py 提供 eval 和 parity，报告保存在本目录外。

<a id="environment"></a>
## 环境

使用 Python 3.10+、NumPy 和 OpenCV 4.x。板端推理需要匹配的 RDK 系统镜像和 hbm_runtime。CPU 评测额外安装 onnxruntime。

<a id="command"></a>
## 命令与保存的输出格式

各模式列出的参数均为必填项。

| 参数 | 模式 | 取值 |
|---|---|---|
| `--root` | eval, parity | ADEChallengeData2016/ |
| `--backend` | eval, parity | x5 / s100 / s100p / s600 或 onnx（仅 eval） |
| `--model` | eval, parity | 对应的 .onnx、.bin 或 .hbm |
| `--output` | eval, parity | 新 JSON 路径 |
| `--cpp-dir` | parity | 100 张按 `<图像主名>.png` 命名的 C++ 标签图 |

全量 2,000 张图的评测墙钟耗时包含文件读写、预处理、推理、解码和指标累计，无法仅凭推理 FPS 推算。百图对照还需逐图启动 C++。实测结果见下文[参考结果](#reference-results)。

在本目录执行。使用新输出路径及已有可写父目录。对照前先编译原生程序。

```bash
ROOT=/data/ADEChallengeData2016
MODEL=../model/x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin
python3 eval_ade20k.py eval --backend onnx --root "$ROOT" --model /data/semseg/onnx/yolo26n-sem-ade20k_op11.onnx --output /data/cpu.json
python3 eval_ade20k.py eval --backend x5 --root "$ROOT" --model "$MODEL" --output /data/x5.json
mkdir /data/ids
images=("$ROOT"/images/validation/*.jpg)
for img in "${images[@]:0:100}"; do
  name=$(basename "$img" .jpg)
  ../runtime/cpp/build/x5/yolo26_semseg --model-path "$MODEL" --test-img "$img" --output "/data/ids/$name.png" || exit 1
done < /dev/null
python3 eval_ade20k.py parity --backend x5 --root "$ROOT" --model "$MODEL" --cpp-dir /data/ids --output /data/parity.json
```

<a id="metrics"></a>
## 指标与对齐

标注用最近邻插值。忽略 0 和填充，1–150 减一映射。按有真实像素的类别平均 IoU，像素准确率为正确像素占有效像素比例。

<a id="outputs"></a>
## 输出文件

JSON 包含 model_sha256 和 150×150 混淆矩阵（行是真值）。parity 比较按文件名排序的前 100 张画布，任一像素差异都会返回非零状态。

<a id="reference-results"></a>
## 参考结果

在冻结提交 `b3b4d222` 上，全部 20/20 组均重新完成了 Python/C++ 百图逐像素对照、Runtime 和 C++ 端到端的单路与双路测速。每组差异像素均为 0。

- **9/20 组 ADE20K 全量精度**（S100、S100P、S600 × `m/l/x`）由冻结版本的评测器重新实测，覆盖全部 2,000 张验证图。
- **11/20 组 ADE20K 全量精度**（X5 × `n/s/m/l/x`，以及 S100、S100P、S600 × `n/s`）复用历史实板结果。每份历史制品的 SHA-256 与当前入选制品完全一致。历史评测与 `b3b4d222` 口径等价，使用同一批 2,000 张验证图、相同的 584,497,884 个有效像素、150×150 混淆矩阵和解码流程（letterbox、双线性上采样、argmax）。冻结版本对这 11 组逐一做了百图复核，Python/C++ 差异像素均为 0。

FP32 使用各平台编译输入的 ONNX 图。PA 为像素准确率。Δ 为板端减 FP32，单位为百分点。

| YOLO26 | 平台 | FP32 mIoU (%) | 板端 mIoU (%) | Δ mIoU (pp) | FP32 PA (%) | 板端 PA (%) | Δ PA (pp) |
|---|---|---|---|---|---|---|---|
| n | X5 | 38.7727 | 38.1431 | -0.6296 | 77.9446 | 77.4168 | -0.5277 |
| n | S100 | 38.7727 | 36.7703 | -2.0025 | 77.9446 | 77.0429 | -0.9016 |
| n | S100P | 38.7727 | 36.7703 | -2.0025 | 77.9446 | 77.0429 | -0.9016 |
| n | S600 | 38.7727 | 36.7836 | -1.9891 | 77.9446 | 77.0619 | -0.8827 |
| s | X5 | 45.6457 | 44.9716 | -0.6741 | 80.5328 | 80.3388 | -0.1941 |
| s | S100 | 45.6457 | 44.7288 | -0.9169 | 80.5328 | 80.2222 | -0.3106 |
| s | S100P | 45.6457 | 44.7288 | -0.9169 | 80.5328 | 80.2222 | -0.3106 |
| s | S600 | 45.6457 | 44.5759 | -1.0698 | 80.5328 | 80.1948 | -0.3381 |
| m | X5 | 47.2742 | 46.4086 | -0.8656 | 81.2833 | 81.0180 | -0.2653 |
| m | S100 | 47.2742 | 46.5203 | -0.7539 | 81.2833 | 81.0187 | -0.2646 |
| m | S100P | 47.2742 | 46.4920 | -0.7821 | 81.2833 | 81.0141 | -0.2692 |
| m | S600 | 47.2742 | 46.4852 | -0.7890 | 81.2833 | 81.0073 | -0.2760 |
| l | X5 | 49.8677 | 48.8794 | -0.9883 | 82.3303 | 82.0334 | -0.2969 |
| l | S100 | 49.8677 | 48.9282 | -0.9396 | 82.3303 | 81.9676 | -0.3627 |
| l | S100P | 49.8677 | 49.0116 | -0.8561 | 82.3303 | 81.9749 | -0.3554 |
| l | S600 | 49.8677 | 49.0352 | -0.8325 | 82.3303 | 82.0044 | -0.3259 |
| x | X5 | 51.2941 | 48.7381 | -2.5560 | 82.7643 | 81.9511 | -0.8132 |
| x | S100 | 51.2941 | 50.4156 | -0.8786 | 82.7643 | 82.4320 | -0.3323 |
| x | S100P | 51.2941 | 50.4120 | -0.8821 | 82.7643 | 82.4368 | -0.3275 |
| x | S600 | 51.2941 | 50.4499 | -0.8443 | 82.7643 | 82.4515 | -0.3128 |

<a id="boundaries"></a>
## 输入要求

eval 支持 onnx、x5、s100、s100p、s600。parity 使用板端后端与含填充区的零基单通道 uint8 PNG。
