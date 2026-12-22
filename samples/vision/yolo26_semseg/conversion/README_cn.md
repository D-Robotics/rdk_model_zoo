[English](README.md) | 简体中文

# YOLO26 SemSeg · 转换

<a id="source-model"></a>
## 源模型与计算图边界

在远端主机从可信 Ultralytics 发布源获取 `yolo26{n,s,m,l,x}-sem-ade20k.pt`，将所选权重放入 `/data`，按发布摘要设置 `SHA256`。按[官方 ADE20K 数据准备步骤](../evaluator/README_cn.md#dataset)解压，保留 images/training。每次导出使用新路径。

使用可信来源的 Ultralytics YOLO26 ADE20K .pt 和独立核验的 SHA-256。随产物记录软件版本和上游修订号。 [AGPL-3.0](UPSTREAM_NOTICE.md)

<a id="directory"></a>
## 目录结构

export.py 提取 logits，batch_flex.py 改写注意力层形状，prepare_calibration.py 校验数据划分，ptq_yamls/ 包含 20 份模板。

<a id="toolchain-targets"></a>
## 工具链与目标配置

- Ultralytics `8.4.153`
- X5 OE `v1.2.8` · hb_mapper `1.24.3` · hbdk `3.49.15` · horizon_nn `1.1.0` · O3/default · set_Softmax_input_int8,set_Softmax_output_int8
- S OE `v3.7.0` · hb_compile `3.5.3` · hbdk `4.7.5` · hmct `2.6.5` · O2/default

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

继续使用同一目录。选 32 张训练图，与 2,000 张验证图的 SHA-256 交集必须为空。X5 读取原始 RGB float32，S 读取归一化 .npy。

```bash
mkdir selected || exit 1
for id in 284 286 392 1553 1775 2222 3600 4640 4811 5108 5777 6324 6613 8637 12261 12703 12884 12889 12941 15623 15731 16149 16295 16391 16669 16711 17793 19087 19251 19354 19597 19755; do
  cp "/data/ADEChallengeData2016/images/training/$(printf 'ADE_train_%08d.jpg' "$id")" selected/ || exit 1
done
python3 "$SRC/prepare_calibration.py" --source selected --validation /data/ADEChallengeData2016/images/validation --output calibration --count 32
```

<a id="compile"></a>
## 编译

在对应 OE 容器内按同路径挂载工作目录与 SRC，在 /data/semseg 执行对应命令。

```bash
X5=openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8-py310
S=ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0
oe() {
  image=$1
  shift
  docker run --rm --network none --shm-size=4g -v "$PWD:$PWD" -w "$PWD" -v "$SRC:$SRC:ro" "$image" "$@"
}
oe "$X5" hb_mapper makertbin --model-type onnx --config "$SRC/ptq_yamls/x5/yolo26n_sem_ade20k_bayese_640x640_nv12.yaml"
oe "$S" hb_compile -c "$SRC/ptq_yamls/s/yolo26n_sem_ade20k_nashe_640x640_nv12.yaml"
```

<a id="validation"></a>
## 验证与结果解释

在远端工作目录检查两份导出图。安装对应制品后，在板端样例根目录执行第二段。示例使用 X5 n，其他板卡需同时替换目标和制品。

```bash
python3 - <<'PYTHON'
import onnx
for op in (11, 17):
    model = onnx.load(f"onnx/yolo26n-sem-ade20k_op{op}.onnx")
    onnx.checker.check_model(model)
    output, = model.graph.output
    assert [d.dim_value for d in output.type.tensor_type.shape.dim] == [1, 150, 80, 80]
PYTHON
```

```bash
set -e
model=model/x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin
sha256sum "$model"
bash runtime/python/run.sh --target x5 --model-path "$model" --output result
python3 - <<'PYTHON'
import cv2
im = cv2.imread("result/canvas.png", cv2.IMREAD_UNCHANGED)
assert im.shape == (640, 640) and im.dtype == "uint8" and im.max() < 150
PYTHON
```

检查编译日志中校准批量是否为 8。用评测脚本对照原图与提取 logits 的 ONNX，再进行板端对照。

<a id="artifacts"></a>
## 输出制品

将 `work/<prefix>/<prefix>.bin` 或 .hbm 复制到板端 `model/<target>/`。 [model](../model/README_cn.md)

<a id="known-gaps"></a>
## 验证边界

Stage 2A 的 20 份制品均保留干净的 default 配方。S100 n（-2.00 pp）和 X5 x（-2.56 pp）的 mIoU 低于浮点基线。两轮调优均未取得明显收益，已停止调优并保留默认配方。最终实测数据见[样例结果](../README_cn.md#expected-results)和[评测器参考结果](../evaluator/README_cn.md#reference-results)。
