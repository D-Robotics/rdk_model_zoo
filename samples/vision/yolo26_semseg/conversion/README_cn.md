[English](README.md) | 简体中文

# YOLO26 SemSeg · 转换

<a id="source-model"></a>
## 源模型与计算图边界

使用可信来源的 Ultralytics YOLO26 ADE20K .pt 和独立核验的 SHA-256。随产物记录软件版本和上游修订号。 [AGPL-3.0](UPSTREAM_NOTICE.md)

<a id="directory"></a>
## 目录结构

export.py 提取 logits，batch_flex.py 改写注意力层形状，prepare_calibration.py 校验数据划分，ptq_yamls/ 包含 20 份模板。

<a id="toolchain-targets"></a>
## 工具链与目标配置

| Target | march | Variant | Python / C++ | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | manual | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | manual | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | manual | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | manual | nashp · .hbm |

X5 OE 使用 hb_mapper 和 opset 11，S OE 使用 hb_compile 和 opset 17。

<a id="export"></a>
## 导出

在安装 torch、ultralytics、onnx、NumPy 和 OpenCV 的远端导出主机，从本目录开始。将 SHA256 设置为可信权重摘要，产物写到仓库外。

```bash
SRC="$PWD"
mkdir -p /data/semseg/onnx
cd /data/semseg
for op in 11 17; do
  python3 "$SRC/export.py" --weights /data/yolo26n-sem-ade20k.pt --sha256 "$SHA256" --opset "$op" --output "onnx/yolo26n-sem-ade20k_op${op}.onnx"
done
```

<a id="calibration"></a>
## 校准数据

继续使用同一目录。选 100 张训练图，与 2,000 张验证图的 SHA-256 交集必须为空。X5 读取原始 RGB float32，S 读取归一化 .npy。

```bash
python3 "$SRC/prepare_calibration.py" --source /data/ADEChallengeData2016/images/training --validation /data/ADEChallengeData2016/images/validation --output calibration --count 100
```

<a id="compile"></a>
## 编译

在对应 OE 容器内按同路径挂载工作目录与 SRC，在 /data/semseg 执行对应命令。

```bash
hb_mapper makertbin --model-type onnx --config "$SRC/ptq_yamls/x5/yolo26n_sem_ade20k_bayese_640x640_nv12.yaml"
hb_compile -c "$SRC/ptq_yamls/s/yolo26n_sem_ade20k_nashe_640x640_nv12.yaml"
```

<a id="validation"></a>
## 验证与结果解释

检查编译日志中校准批量是否为 8。用评测脚本对照原图与提取 logits 的 ONNX，再进行板端对照。

<a id="artifacts"></a>
## 输出制品

将 `work/<prefix>/<prefix>.bin` 或 .hbm 复制到板端 `model/<target>/`。 [model](../model/README_cn.md)

<a id="known-gaps"></a>
## 验证边界

模板待 OE 验证与精度调优，暂无板端实测数据。
