[English](README.md) | 简体中文

# YOLO26 ReID · 转换

<a id="source-model"></a>
## 源模型与计算图边界

获取可信的 YOLO26-ReID 权重或归一化 ONNX：MSMT17 变体为 `yolo26{n,s,m,l,x}-reid`，Market-1501 微调变体为 `yolo26{n,s,m,l,x}-reid-market`。将所选文件放入 `$WEIGHTS_DIR`，按发布摘要设置 `SHA256`。`.onnx` 输入必须是标准静态 FP32 图，包含 NCHW RGB 图像输入和一个由 `BatchNormalization` 之后最后一个 `Div` 产生的 512 维输出（归一化特征）；导出器会将输入固定为 `[1, 3, 448, 448]` 并在归一化前截取特征。`.pt` 输入必须能通过 Ultralytics `YOLO` 加载为 `ReidModel`，满足 `embed_dim == 512`、`train_args.imgsz == 448` 且训练数据为 Market-1501。随产物记录软件版本和上游修订号。 [AGPL-3.0](UPSTREAM_NOTICE.md)

每次导出使用新输出路径。本仓库不包含权重、数据集或编译制品。

<a id="directory"></a>
## 目录结构

`export.py` 校验并导出面向 X5 或 S OE 的归一化 ONNX 或 Market-1501 `.pt`；`prepare_calibration.py` 校验 Market-1501 数据划分并生成 X5 与 S 校准输入；`ptq_yamls/` 包含 40 份模板，其中 `x5/` 下 10 份、`s/` 下 30 份（覆盖 s100、s100p、s600 组合）。

<a id="toolchain-targets"></a>
## 工具链与目标配置

- 提供 `ReidModel` 的 Ultralytics YOLO26-ReID 源码；导出依赖 torch、onnx、onnxruntime、onnxslim、NumPy 和 OpenCV。
- X5 OE `v1.2.8`（`openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8-py310`）· `hb_mapper makertbin` · `optimize_level: O3` · 除 `yolo26m-reid-market` 外使用 default 校准 · `optimization: set_Softmax_input_int8,set_Softmax_output_int8`
- S OE `v3.7.0`（`ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0`）· `hb_compile` · `optimize_level: O2` · 除 `yolo26m-reid-market` 外使用 default 校准 · `extra_params: input_no_padding=true, output_no_padding=true`

> **X5 · `yolo26m-reid-market` · Market-1501**
>
> FP32 mAP 为 75.368%。两轮均使用 `calibration_type: max`，降幅按未舍入值计算。
>
> **推荐配置（`max_percentile: 0.9999`）**：mAP 71.163%，下降 4.205 pp，低于 5 pp 门槛。
>
> **对比基线（`max_percentile: 1.0`）**：mAP 61.624%，下降 13.743 pp。

**S 系列 · `yolo26m-reid-market` · Market-1501**

FP32 mAP 为 75.368%。默认校准选出的 0.99995 在三板上均超出 5 pp 门槛。采用 `calibration_type: max`、`max_percentile: 0.9999` 和 `jobs: 2`，降幅按未舍入值计算。

| 平台 | 默认 0.99995 · mAP | 降幅 (pp) | 推荐 0.9999 · mAP | 降幅 (pp) |
|---|---:|---:|---:|---:|
| S100 | 70.092% | 5.275 | 70.589% | 4.778 |
| S100P | 70.092% | 5.275 | 70.589% | 4.778 |
| S600 | 70.022% | 5.346 | 70.580% | 4.788 |

全部配方均使用 `input_type_rt: nv12`、`input_type_train: rgb`、`input_layout_train: NCHW`、`norm_type: data_scale`、`scale_value: 0.003921568627451`、`cal_data_type: float32`、`compile_mode: latency`、`debug: true`。其余配方的 `jobs` 均为 1。X5 配方使用 `./onnx/<name>_op11.onnx` 与 `./calibration/x5`；S 配方使用 `./onnx/<name>_op17.onnx` 与 `./calibration/s`。

| Target | march | Variant | 获取方式 | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | 下载 | bayese · .bin |
| s100 | nash-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | 下载 | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | 下载 | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | 下载 | nashp · .hbm |

X5 OE 使用 `hb_mapper makertbin` 和 opset 11，S OE 使用 `hb_compile` 和 opset 17。

<a id="export"></a>
## 导出

在安装 torch、带 ReID 支持的 ultralytics、onnx、onnxruntime、onnxslim、NumPy 和 OpenCV 的 Python 环境中，从本目录开始。设置 `WORK_DIR`、`WEIGHTS_DIR` 以及可信输入摘要 `SHA256`，产物写到仓库外。

```bash
SRC="$PWD"
WORK_DIR="${WORK_DIR:-$HOME/yolo26_reid_work}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$WORK_DIR/weights}"
mkdir -p "$WORK_DIR/onnx"
cd "$WORK_DIR"
for op in 11 17; do
  python3 "$SRC/export.py" --weights "$WEIGHTS_DIR/yolo26n-reid.onnx" --sha256 "$SHA256" --opset "$op" --output "onnx/yolo26n-reid_op${op}.onnx"
done
```

Market-1501 权重使用 `.pt` 源；对每个变体及 `-market` 后缀重复命令。每个 `.pt` 导出会在编译输入旁写出 `<output-stem>.normalized.onnx` 作为上游参考图，并在输出目录的 `manifest.json` 中记录输出摘要。

```bash
for op in 11 17; do
  python3 "$SRC/export.py" --weights "$WEIGHTS_DIR/yolo26n-reid-market.pt" --sha256 "$SHA256" --opset "$op" --output "onnx/yolo26n-reid-market_op${op}.onnx"
done
```

导出器在加载前校验输入 SHA-256，拒绝覆盖已存在输出，校验 `--weights`/`--output` 后缀，并用三组固定随机输入的归一化 512 维特征对比截取图与原图（`atol=2e-4`，`rtol=1e-4`），最后在暂存产物完成后才更新 `manifest.json`。X5 导出将校验通过的计算图降为 opset 11、`ir_version=7`；S 导出保留 opset 17，或将校验通过的 opset 20 图降为 opset 17、`ir_version=8`。

<a id="calibration"></a>
## 校准数据

继续使用同一工作目录。准备包含 32 张 Market-1501 `bounding_box_train` 裁剪图的数据源目录。`prepare_calibration.py` 对 `query` 的 3,368 张和 `bounding_box_test` 的全部 19,732 张（含 `-1_*` 干扰图）进行 SHA-256 查重。这 23,100 张图是 19,281 张有效评测图的严格超集，与校准集的交集必须为空。X5 读取无文件头的 float32 NCHW RGB 文件（值域 [0, 255]），S 读取除以 255 的归一化 NCHW `.npy`。默认 `--count` 为 32。

```bash
D="${MARKET1501_ROOT:?Set MARKET1501_ROOT to Market-1501-v15.09.15}"
mkdir selected || exit 1
count=0
for f in "$D"/bounding_box_train/*.jpg; do
  cp "$f" selected/ || exit 1
  count=$((count + 1))
  [ "$count" -eq 32 ] && break
done
test "$count" -eq 32 || exit 1
python3 "$SRC/prepare_calibration.py" --source selected --validation "$D" --output calibration --count 32
```

脚本会拒绝已存在输出路径、不完整验证集、重复校准文件以及任何 SHA-256 重叠，并生成 `x5/` 下的原始 float32 `.bin`、`s/` 下的归一化 `.npy` 以及记录校准摘要、验证数量与重叠数量的 `manifest.json`。

<a id="compile"></a>
## 编译

在对应 OE 容器内按同路径挂载工作目录与 SRC，在 `$WORK_DIR` 执行对应命令。40 份 YAML 模板覆盖全部目标板/变体组合，选择 `output_model_file_prefix` 与目标制品名一致的配方。

```bash
X5=openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8-py310
S=ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0
oe() {
  image=$1
  shift
  docker run --rm --network none --shm-size=4g -v "$PWD:$PWD" -w "$PWD" -v "$SRC:$SRC:ro" "$image" "$@"
}
oe "$X5" hb_mapper makertbin --model-type onnx --config "$SRC/ptq_yamls/x5/yolo26n_reid_bayese_448x448_nv12.yaml"
oe "$S" hb_compile -c "$SRC/ptq_yamls/s/yolo26n_reid_nashe_448x448_nv12.yaml"
```

Market-1501 变体使用带 `_reid_market_` 的配方名，例如 `yolo26n_reid_market_bayese_448x448_nv12.yaml`。S100P 或 S600 需将配方中的 `nashe` 替换为 `nashm` 或 `nashp`，并对应 `nash-m` 或 `nash-p`。

<a id="validation"></a>
## 验证与结果解释

在转换工作目录检查导出图。安装对应制品后，在板端样例根目录执行第二段。示例使用 X5 `n`，其他板卡和变体需同时替换目标和制品。

```bash
python3 - <<'PYTHON'
import onnx
for path in ("onnx/yolo26n-reid_op11.onnx", "onnx/yolo26n-reid_op17.onnx"):
    model = onnx.load(path)
    onnx.checker.check_model(model)
    image, = model.graph.input
    output, = model.graph.output
    assert [d.dim_value for d in image.type.tensor_type.shape.dim] == [1, 3, 448, 448]
    assert [d.dim_value for d in output.type.tensor_type.shape.dim] == [1, 512]
PYTHON
```

```bash
set -e
model=model/x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin
sha256sum "$model"
bash runtime/python/run.sh --target x5 --model-path "$model" --output result
python3 - <<'PYTHON'
import json, math
from pathlib import Path
embedding = json.loads(Path("result/embedding.json").read_text())
assert len(embedding) == 512
assert abs(math.sqrt(sum(v * v for v in embedding)) - 1.0) < 1e-9
PYTHON
```

检查编译日志中的校准批次与警告，再用[评测器](../evaluator/README_cn.md)在 Market-1501 上验证精度和 Python/C++ 一致性。

<a id="artifacts"></a>
## 输出制品

将 `work/<prefix>/<prefix>.bin` 或 `.hbm` 从转换工作目录复制到板端 `model/<target>/`。 [model](../model/README_cn.md)

<a id="known-gaps"></a>
## 补充准备与验证边界

- 全部 40 个目标板/变体组合已完成板端精度、百图一致性与吞吐验证；上述调优结果适用于 X5 与 S 系列的 Market-1501 测试。详见[预期结果](../README_cn.md#expected-results)。
- 下载脚本从公网 OSS 获取模型，并校验字节数和 SHA-256。
- 需要用户自行提供可信的 YOLO26-ReID 权重（MSMT17 或 Market-1501）、完整的 Market-1501 数据集与对应 OE 容器镜像；导出或编译前核对所有 SHA-256 并随转换清单保存。
