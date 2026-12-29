[English](README.md) | 简体中文

# XFeat 转换

<a id="source-model"></a>
## 源模型

- [VeRLab XFeat](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a)
- PyTorch `weights/xfeat.pt` · [SHA-256](../UPSTREAM_NOTICE.md)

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

导出器校验源文件和权重哈希，用步长为 8 的固定独热卷积替代 `unfold`。

导出器用固定随机种子生成图像，在字节编码前对灰度图做精确的实例标准化，并逐个对比导出模型与原版 PyTorch 的输出。`manifest.json` 保存最大误差、atol 和 rtol。

<a id="calibration"></a>
## 校准

三张仓库示例图仅用于检查转换流程。部署时应替换为目标相机的代表性帧。

```bash
mkdir -p "$D/cal"
cp datasets/coco/assets/{bus,kite}.jpg datasets/imagenet/asset/zebra_cls.jpg "$D/cal/"
```

编译脚本在单层目录内查找 JPEG、PNG 或 PPM 图像。CPU 对图像做标准化，按 `clip(floor(128.5 + 32z), 0, 255)` 编码。模型输入端减 128 再乘 1/32。

max 校准使用的数据取决于板卡。

- **X5**　使用编码后的 RGB CHW 数据。
- **S 系列**　模拟 BT.601 视频范围的 NV12 往返转换，再对 RGB 数据做标准化。

`calibration.py` 保留所有原图，按文件名排序后每四张选一张，交替应用 1.8 和 0.65 的 gamma 校正。以下示例从 COCO128 训练集生成 160 张校准图。

请遵守原图许可，校准图与 HPatches 评测图保持独立。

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

若匹配精度下降，换用新目录并添加 `--feats-int16`。此选项只改变输出 `feats` 的末层卷积的输入激活精度，权重沿用编译器默认设置。可靠性分支也使用 `feats`，请复测全部指标。

若关键点、可靠性和描述子分支均有量化损失，可尝试以下混合精度配置。同时比较精度、推理耗时和模型大小。

- `--sensitive-int16` 只调整 `block3`、`block_fusion`、`keypoint_head` 和 `heatmap_head` 的卷积输入激活，与 `--feats-int16` 互斥。
- `--max-percentile` 取值范围为 (0,1]，X5 默认 0.9999，S 系列默认 1.0。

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
