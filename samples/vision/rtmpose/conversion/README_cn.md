[English](README.md) | 简体中文

# RTMPose 转换

<a id="source-model"></a>
## 源模型

使用 [MMPose RTMPose](https://github.com/open-mmlab/mmpose/tree/v1.3.2/projects/rtmpose) 的 hand5 M、AIC/COCO S 和 COCO-WholeBody M。[weights.json](weights.json) 锁定官方下载链接和完整 SHA-256。许可见 [NOTICE](../NOTICE)。

<a id="directory"></a>
## 目录

`export.py` 导出静态图，`compile.py` 写入校准张量和 YAML 并调用 OE，`weights.json` 登记权重。

<a id="toolchain-targets"></a>
## 工具链

使用 x86 Linux、Python 3.10。分开使用导出环境、X5 OE 1.2.8-py310（`hb_mapper` 1.24.3）与 S OE 3.7.0（`hb_compile`、HBDK 4.7.5）。每个环境均从仓库根执行，挂载相同的仓库外 `D` 目录并设置变量。

```bash
export D="$HOME/rtmpose-work"
mkdir -p "$D"
export PYTHONPATH="$PWD"
```

| Target | march | opset | NV12 | File |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `rtmpose_<id>_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `rtmpose_<id>_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `rtmpose_<id>_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `rtmpose_<id>_s600.hbm` |

| Variant | id | H × W | simcc_x | simcc_y |
| --- | --- | --- | --- | --- |
| hand-21 | hand_21 | 256 × 256 | 1×21×512 | 1×21×512 |
| body-17 | body_17 | 256 × 192 | 1×17×384 | 1×17×512 |
| wholebody-133 | wholebody_133 | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="export"></a>
## 静态导出

在独立环境安装依赖并按目标导出。离线权重用 `--weights FILE`。切换 `--variant` 时更换输出目录。导出脚本严格加载参数，校验 ONNX 图，对三组固定输入逐头比较 PyTorch 与 ORT（`atol=1e-4`、`rtol=1e-3`）。保留同目录的 `manifest.json` 和 `model.onnx`。

```bash
python3 -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install numpy==1.23.5 onnx==1.15.0 onnxruntime==1.19.0 opencv-python==4.6.0.66 mmengine==0.10.7 mmcv==2.1.0 mmdet==3.3.0 xtcocotools==1.14.3 mmpose==1.3.2 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.1/index.html
```

X5 的手部和全身模型将 7×7×768 卷积按输入通道分成两路 7×7×384，求和且只加一次偏置。每路均满足 32767 上限，数值基准仍为拆分前的 PyTorch 双头输出。编译器可能在 CPU 上做末尾形状变换。

### X5

```bash
python3 -m samples.vision.rtmpose.conversion.export --target x5 --variant body-17 --output-dir "$D/export"
```

### S100 / S100P / S600

```bash
for T in s100 s100p s600; do
  python3 -m samples.vision.rtmpose.conversion.export --target "$T" --variant body-17 --output-dir "$D/$T-export"
done
```

<a id="calibration"></a>
## 校准

使用单层 JPG/PNG 目录，每图一只手或一人，紧贴目标裁剪。建议先选 100–500 张代表性训练图，排除评测数据。`compile.py` 读取全部图片并将整框扩大 1.25 倍，生成 float32 RGB CHW。X5 mapper 在转 NV12 前使用 0–255，S 使用 (RGB − [123.675,116.28,103.53]) / [58.395,57.12,57.375]。仅验证流程时可从仓库示例生成九张裁剪图。

```bash
mkdir -p "$D/people"
python3 - "$D/people" <<'END'
import cv2, sys
from pathlib import Path
im = cv2.imread('datasets/coco/assets/bus.jpg')
for i,(x,y,r,b) in enumerate([(48,390,245,905),(221,400,345,860),(667,375,809,878)]):
    for j in range(3):
        crop = im[y-j*10:b+j*10,x-j*6:r+j*6]
        assert cv2.imwrite(str(Path(sys.argv[1])/f'{i}-{j}.png'), crop)
END
```

<a id="compile"></a>
## 在 OE 中编译

使用新输出目录。INT8 max 校准分位数 X5 为 0.9999，S 为 1.0，O1、单核、双编译任务。配对精度下降时另选新目录添加 `--tail-int16`。只为 GAU 与 cls_x/cls_y 的 MatMul 第一输入申请 INT16，分别使用 X5 `node_info.InputType0` 和 S `quant_config.node_config.input0`。核对编译日志中实际精度后重新评测。

精度优先时可在独立目录中试用 `--activation-int16`，与 `--tail-int16` 互斥。S 系列通过 `quant_config.model_config.all_node_type` 请求 INT16 激活。X5 对图像入口之后、权重为常量的 Conv 和 MatMul 请求 INT16 第一输入，动态 GAU 矩阵乘保留编译器默认精度。X5 wholebody-133 用 0.99999 分位数抑制 GAU 异常峰值，其他配置用 1.0 做 max 校准。权重和输入输出格式不变。S 系列可用 `--optimize-level O0` 缩短编译时间，默认 O1。请分别测量两种配置的耗时。检查编译日志中的实际层精度并在目标板上测量延迟。

校准时选择有代表性的单人或单手裁剪图，按原图与评测集隔离。比较精度开关时固定裁剪图。请同时核对实际 NV12 输入下的 SimCC 输出和配对 AP，仅靠编译器余弦相似度无法判定精度。

```bash
python3 -m samples.vision.rtmpose.conversion.compile --export-dir "$D/export" --images "$D/people" --output-dir "$D/build-a16" --activation-int16
```

### X5 · hb_mapper makertbin

```bash
python3 -m samples.vision.rtmpose.conversion.compile --export-dir "$D/export" --images "$D/people" --output-dir "$D/build"
sha256sum "$D/build/compiled/rtmpose_body_17_x5.bin"
```

### S100 / S100P / S600 · hb_compile

```bash
for T in s100 s100p s600; do
  python3 -m samples.vision.rtmpose.conversion.compile --export-dir "$D/$T-export" --images "$D/people" --output-dir "$D/$T-build"
done
```

<a id="validation"></a>
## 检查产物

在对应 OE 环境分别查看模型信息。对照矩阵核验 march、`image` 或 `image_y/image_uv`、`simcc_x` 和 `simcc_y`。X5 尾部可能多一维 1。Argmax 在 CPU 完成。复制 BIN 到 X5 后运行，检查 17 组三元组。

```bash
hrt_model_exec model_info --model_file "$D/build/compiled/rtmpose_body_17_x5.bin"
hrt_model_exec model_info --model_file "$D/s100-build/compiled/rtmpose_body_17_s100.hbm"
```

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```

<a id="artifacts"></a>
## 产物

每个构建目录的 `compiled/` 保存表中模型。复现时保留 `inputs.json`（有序图片哈希）、`calibration/` 和 `config.yaml`。

<a id="known-gaps"></a>
## 补充准备

自行准备授权裁剪图和对应板端库。多人整图校准可能严重影响 logits 的量化范围。用[评测器](../evaluator/README_cn.md)在独立数据上验证。
