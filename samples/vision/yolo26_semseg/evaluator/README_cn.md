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

eval 预计耗时为单图平均耗时的 2,000 倍，parity 为两端单图耗时之和的 100 倍，含逐图启动 C++ 的开销。假设每端每图 0.5 秒，分别约需 17 分钟和 100 秒。板端实际耗时待 Stage 2B 测量。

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

当前模板尚未进行全量评测和板端一致性验证。

<a id="boundaries"></a>
## 输入要求

eval 支持 onnx、x5、s100、s100p、s600。parity 使用板端后端与含填充区的零基单通道 uint8 PNG。
