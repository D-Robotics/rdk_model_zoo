[English](README.md) | 简体中文

# XFeat 转换

<a id="source-model"></a>
## 源模型

[VerLab XFeat](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) • PyTorch `weights/xfeat.pt` • [SHA-256](../UPSTREAM_NOTICE.md)

<a id="directory"></a>
## 目录

使用 `export.py` 导出静态 ONNX，使用 `calibration.py` 生成校准增广图，使用 `compile.py` 生成校准数据和 YAML 并调用 OE。

<a id="toolchain-targets"></a>
## 工具链

X5 OE 1.2.8（`hb_mapper`），S OE 3.7.0（`hb_compile`）。

| Target | march | opset | NV12 | Python / C++ |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `xfeat_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `xfeat_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `xfeat_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `xfeat_s600.hbm` |

<a id="export"></a>
## 导出

均从仓库根目录执行。x86 主机使用含 PyTorch 2.6 CPU、ONNX 和 ONNX Runtime 的 S OE 3.7.0。各环境共享仓库外的工作目录。

```bash
export D="$HOME/xfeat-work"
mkdir -p "$D"
git clone https://github.com/verlab/accelerated_features.git "$D/upstream"
git -C "$D/upstream" checkout e92685f57f8318b18725c5c8c0bd28c7fe188d9a
for op in 11 17; do
  python3 -m samples.vision.xfeat.conversion.export --upstream "$D/upstream" --opset "$op" --output-dir "$D/export$op"
done
```

导出器校验源文件和权重哈希。固定随机种子生成图像，使用字节编码前精确的灰度实例标准化结果，与原版 PyTorch 逐输出对照。`manifest.json` 保存最大误差、atol 和 rtol。固定步长 8 的独热卷积替代 unfold。

<a id="calibration"></a>
## 校准

三张仓库示例图仅用于检查转换流程。部署时应替换为目标相机的代表性帧。

```bash
mkdir -p "$D/cal"
cp datasets/coco/assets/{bus,kite}.jpg datasets/imagenet/asset/zebra_cls.jpg "$D/cal/"
```

下方编译命令扫描单层目录的 JPEG、PNG 或 PPM。使用 max 校准，X5 保存编码后的 RGB CHW，S 系列保存模拟 BT.601 视频范围 NV12 往返后的标准化 RGB。CPU 标准化后按 clip(floor(128.5 + 32z), 0, 255) 编码，图前端减 128 再乘 1/32。

可选的 `calibration.py` 从独立训练图目录生成曝光变化样本。按文件名排序，每四张选一张，交替应用 1.8 和 0.65 的 gamma 校正，原图也全部保留。以下示例使用 COCO128 训练图，生成 160 张校准图。遵守上游图像许可，校准集与 HPatches 评测集保持独立。

```bash
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip -o "$D/coco128.zip"
echo "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e  $D/coco128.zip" | sha256sum -c - && unzip -q "$D/coco128.zip" -d "$D"
python3 -m samples.vision.xfeat.conversion.calibration --images "$D/coco128/images/train2017" --output-dir "$D/cal160"
```

<a id="compile"></a>
## 编译

TARGET 取上表板卡 ID，使用未占用的输出路径。

```bash
export D="$HOME/xfeat-work"
TARGET=s100
OP=17
if [ "$TARGET" = x5 ]; then OP=11; fi
python3 -m samples.vision.xfeat.conversion.compile --export-dir "$D/export$OP" --images "$D/cal" --target "$TARGET" --output-dir "$D/$TARGET"
```

若配对匹配指标下降，更换输出目录并添加 `--feats-int16`。仅覆盖输出 feats 的末层卷积输入激活精度，权重保留编译器默认值。可靠性分支也使用 feats，需复测全部指标。

若关键点、可靠性和描述子分支均有量化损失，可试用以下混合精度配置。`--sensitive-int16` 仅指定 block3、block_fusion、keypoint_head 和 heatmap_head 的卷积输入激活，与 `--feats-int16` 互斥。`--max-percentile` 取 (0,1]，未指定时 X5 为 0.9999，S 系列为 1.0。比较精度时也需记录推理耗时与模型大小。

```bash
python3 -m samples.vision.xfeat.conversion.compile --export-dir "$D/export$OP" --images "$D/cal160" --target "$TARGET" --output-dir "$D/${TARGET}_mixed" --max-percentile 0.9999 --sensitive-int16
```

<a id="validation"></a>
## 检查与运行

检查编译日志的 NV12 输入和三个 60×80 的 NCHW 输出，通道数依次为 64、65、1。

```bash
cat "$D/export$OP/manifest.json"
cat "$D/$TARGET/config.yaml"
```

将 compiled 目录复制到 S100 的相同路径。从仓库根目录用同一张图检查匹配。

```bash
export D="$HOME/xfeat-work"
MODEL="$D/s100/compiled/xfeat_s100.hbm"
IMG=datasets/coco/assets/bus.jpg
bash samples/vision/xfeat/runtime/python/run.sh --target s100 --model-path "$MODEL" --image0 "$IMG" --image1 "$IMG" --output-dir "$D/pair"
```

<a id="artifacts"></a>
## 产物路径

`$D/export{11,17}/model.onnx` → `$D/<target>/compiled/xfeat_<target>.bin`（X5）/ `.hbm`（S）。

<a id="known-gaps"></a>
## 部署检查

NV12 裁剪和舍入不在 FP32 导出容差内。使用独立的 [HPatches 图像对](../evaluator/README_cn.md)评估端到端效果。
