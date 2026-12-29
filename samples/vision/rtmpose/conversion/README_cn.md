[English](README.md) | 简体中文

# RTMPose 转换

<a id="source-model"></a>
## 源模型

使用 [MMPose RTMPose](https://github.com/open-mmlab/mmpose/tree/v1.3.2/projects/rtmpose) 的 hand5 M、AIC/COCO S 和 COCO-WholeBody M。[weights.json](weights.json) 锁定官方下载链接和完整 SHA-256。许可见 [NOTICE](../NOTICE)。

<a id="directory"></a>
## 目录结构

- `weights.json` 记录权重地址和 SHA-256。
- `export.py` 导出静态 ONNX 图并与 PyTorch 对比。
- `compile.py` 准备校准张量、写入 YAML 并调用 OE。

<a id="toolchain-targets"></a>
## 工具链与目标

在 x86 Linux 上使用 Python 3.10，为导出和编译分别准备环境。各环境挂载同一仓库外目录 `D`，从仓库根目录执行下面的环境设置命令。

- **导出**　独立 Python 环境，按下一节安装依赖
- **X5**　OE 1.2.8-py310，`hb_mapper` 1.24.3
- **S 系列**　OE 3.7.0，`hb_compile` 和 HBDK 4.7.5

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
## 导出静态 ONNX

安装导出依赖。离线时通过 `--weights FILE` 指定对应权重。每组板卡和 `--variant` 使用独立的输出目录。

```bash
python3 -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install numpy==1.23.5 onnx==1.15.0 onnxruntime==1.19.0 opencv-python==4.6.0.66 mmengine==0.10.7 mmcv==2.1.0 mmdet==3.3.0 xtcocotools==1.14.3 mmpose==1.3.2 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.1/index.html
```

脚本严格加载权重并检查 ONNX 图。对三组固定输入，逐个比较两路输出与 PyTorch 的结果（`atol=1e-4`、`rtol=1e-3`）。保留同目录的 `manifest.json` 和 `model.onnx`。

X5 手部和全身模型将 7×7×768 卷积按输入通道拆成两路 7×7×384，以满足 32767 上限。两路结果相加时只加一次偏置，仍用拆分前的 PyTorch 输出做对照。编译器可能将末尾的形状变换放在 CPU 上。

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
## 校准数据

从训练集中选择 100–500 张有代表性的图片，排除评测图像。每张 JPG 或 PNG 紧贴单人或单手裁剪，放入同一层目录。`compile.py` 将每个框扩展 1.25 倍，按 CHW 顺序写入 float32 RGB 数据。

- **X5**　mapper 在转 NV12 前读取 0–255 的 RGB 值。
- **S 系列**　使用 `(RGB − [123.675,116.28,103.53]) / [58.395,57.12,57.375]`。

首次编译 INT8 模型时，可用仓库样图生成九张裁剪图。评测精度前请换成有代表性的训练集裁剪图。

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

每次编译使用新目录，比较精度时保持校准图不变。默认 INT8 采用 max 校准（X5 分位数 0.9999，S 系列 1.0）、单核、双编译任务和 O1。S 系列可用 `--optimize-level O0` 缩短编译时间。

### 精度选项

以下两个开关互斥，权重和输入输出格式保持不变。

- **`--tail-int16`** 仅将 GAU 和 cls_x/cls_y 的 MatMul 输入 0 设为 INT16。
  - X5 用 `node_info.InputType0`。
  - S 系列用 `quant_config.node_config.input0`。
- **X5 的 `--activation-int16`** 为图像入口之后、权重为常量的 Conv 和 MatMul 第一输入申请 INT16。动态 GAU 矩阵乘保留编译器默认精度。
- **S 系列的 `--activation-int16`** 通过 `quant_config.model_config.all_node_type` 申请 INT16 激活。

启用 `--activation-int16` 时，X5 wholebody-133 用 0.99999 分位数抑制 GAU 异常峰值，其余配置用 1.0 做 max 校准。

在编译日志中核对各层实际精度。分别测量每个模型的板端延迟，对比 NV12 输入下的 SimCC 输出和配对 AP。

### X5 使用 INT16 激活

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
## 检查编译产物

在对应的 OE 环境中分别运行 `model_info`。

- 按板卡表核对 march 和输入名（`image` 或 `image_y/image_uv`）。
- 按变体表核对 `simcc_x` 和 `simcc_y`。X5 末尾可能多一维 1。CPU 负责计算 argmax。

```bash
hrt_model_exec model_info --model_file "$D/build/compiled/rtmpose_body_17_x5.bin"
hrt_model_exec model_info --model_file "$D/s100-build/compiled/rtmpose_body_17_s100.hbm"
```

将 BIN 复制到 X5 的相同路径，核对 SHA-256 与编译时一致。从仓库根目录运行，检查终端输出的 17 组 `[x, y, score]` 和 `$D/results/pose.png`。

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
