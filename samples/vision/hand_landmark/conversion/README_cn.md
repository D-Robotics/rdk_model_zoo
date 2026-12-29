[English](README.md) | 简体中文

# 模型导出与编译

<a id="source-model"></a>
## 源模型

`export.py` 将 [MediaPipe v1 任务包](UPSTREAM_NOTICE.md) 下载为 `$O/hand.task`。导出前校验任务包和两份 float16 TFLite 权重的 SHA-256。

<a id="directory"></a>
## 目录结构

- `export.py` 导出静态 FP32 ONNX 模型。
- `prepare.py` 生成校准张量与各板卡的 YAML 配置。
- `x5_palm.py` 拆分并校验 X5 手掌模型的 PReLU 斜率。
- `UPSTREAM_NOTICE.md` 记录源文件哈希与许可。

<a id="toolchain-targets"></a>
## OpenExplorer 目标

| 目标 | OE / march | 手掌 | 关键点 | 运行时 |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="export"></a>
## 静态 ONNX

在主机上启用 Python 3.11 虚拟环境，从仓库根目录执行。

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
python3 -m pip install numpy==1.26.4 onnx==1.16.2 onnxruntime==1.19.2 tflite==2.18.0 tflite-runtime==2.14.0 opencv-python-headless==4.10.0.84 PyYAML
python3 -m samples.vision.hand_landmark.conversion.export --output-dir "$O"
```

- 两种 opset 均输入 [0,1] 范围的 RGB float32 NCHW 张量。导出时折叠反量化，固定卷积填充参数，将通道 Pad 改为 Concat。
- 检测后处理在 CPU 上运行。导出时移除世界坐标输出头。
- 每个模型用两组固定种子输入逐头对照 TFLite，容差为 `atol=0.001`、`rtol=0.0001`。各输出头误差与哈希见 `manifest.json`。

### X5 手掌 PReLU 量化

Mapper 1.24.3 可能将绝对值超过最大正斜率的负 PReLU 系数变为正值。请在独立目录导出 X5 的 opset 11 模型。

| `--x5-palm` | 作用 |
| --- | --- |
| `original`（默认） | 保留原始图结构。 |
| `split` | 受影响的通道先用斜率 4，再用原斜率的四分之一。其余通道先用斜率 1，保持浮点函数不变。 |
| `split-dense` | 进一步将四处步长为 2 的深度卷积等价改写为对角权重卷积，减小 INT8 回退的影响。 |

先准备[校准图像目录](#calibration)。对比手掌模型时固定关键点模型。

```bash
D="$O/x5-palm"
python3 -m samples.vision.hand_landmark.conversion.export --output-dir "$D" --x5-palm split-dense
python3 -m samples.vision.hand_landmark.conversion.prepare --target x5 --output-dir "$D" --scenes "$O/scenes" --crops "$O/crops" --palm-int16
```

将 `$D` 挂载到 Mapper 环境，进入其 `x5/` 子目录执行编译。

```bash
hb_mapper makertbin --model-type onnx -c palm.yaml
```

回到主机仓库根目录，逐通道检查量化斜率的符号。

```bash
python3 -m samples.vision.hand_landmark.conversion.x5_palm --reference "$D/palm_11.onnx" --quantized "$D/x5/palm/palm_quantized_model.onnx"
```

<a id="calibration"></a>
## 校准

将完整场景放入 `$O/scenes`，摆正的正方形单手裁剪图放入 `$O/crops`。脚本读取全部 JPEG 和 PNG，每个目录至少一张。建议每阶段准备 100 张以上代表性图像，并排除评测图。

发布模型用同一场景的 12 张增强图校准手掌检测器，用两个裁剪区域校准关键点模型。更换校准图会改变编译产物。

下方基础命令使用工具链默认精度。`T` 可选 `x5`、`s100`、`s100p` 或 `s600`。

```bash
T=x5
python3 -m samples.vision.hand_landmark.conversion.prepare --output-dir "$O" --target "$T" --scenes "$O/scenes" --crops "$O/crops"
```

### 发布模型配置

两阶段均采用 max 校准，读取 RGB CHW float32 数据。两类运行时输入适配器都对相机像素执行 1/255 缩放。

| 板卡 | 导出 | `prepare` 追加参数 | 校准范围 |
| --- | --- | --- | --- |
| X5 | opset 11，使用 `--x5-palm split-dense`，保留原关键点图 | `--palm-int16` | 经输入适配器，使用 [0,255] |
| S 系列 | 原始 opset 17 | `--palm-int16 --landmark-int16` | 校准原图，使用 [0,1] |

### 校准与精度选项

每次实验使用独立目录。对外输出均为 float32。

- `--palm-calibration kl` 仅将手掌检测器改为 KL 校准。对比时固定关键点模型。
- `--palm-int16` 为手掌网络中间 Conv、PRelu 和 Add 输出请求 INT16。四个 SSD 投影层保留编译器默认精度。
- `--landmark-int16` 为关键点网络中间特征请求 INT16。三个输出投影保持默认精度。
- `--coord-int16` 仅指定 `landmarks_conv` 坐标投影输出为 INT16。

两种中间特征选项均需 ONNX Python 包，可能增加模型大小和延迟。请检查编译日志及节点类型，确认哪些节点回退到 INT8。采用 max 校准时，可只替换手掌模型，复测完整流水线和多手场景。

<a id="compile"></a>
## 编译

将输出目录以读写方式挂载到对应 OE 环境，O 设为挂载路径，T 与上一步一致。使用 X5 Mapper 1.24.3（O2）或 S 系列 horizon_tc_ui 3.5.3（O0）。

```bash
cd "$O/$T"
for stage in palm landmark; do
  if [ "$T" = x5 ]; then
    hb_mapper makertbin --model-type onnx -c "$stage.yaml" || exit 1
  else
    hb_compile -c "$stage.yaml" || exit 1
  fi
done
```

<a id="validation"></a>
## 检查与运行

在 `$O/$T` 下检查输入，X5 使用连续 NV12，S 系列使用分平面 NV12。手掌检测应有两个 float32 输出，关键点模型应有三个。

```bash
ext=hbm
if [ "$T" = x5 ]; then ext=bin; fi
for stage in palm landmark; do hrt_model_exec model_info --model_file "$stage/$stage.$ext"; done
```

将双模型复制到板端，按 [Python 运行命令](../runtime/python/README_cn.md#usage)传入编译产物路径。检查 `hands.json` 中每只手是否有 21 个点。

<a id="artifacts"></a>
## 产物

- X5 将 `palm_11.onnx` 和 `landmark_11.onnx` 编译为 `.bin`。
- S 系列将 `palm_17.onnx` 和 `landmark_17.onnx` 编译为 `.hbm`。

[板卡表](#toolchain-targets)列出相对于 `$O` 的产物路径。每组模型使用独立输出目录。

<a id="known-gaps"></a>
## 部署前提

准备与实际场景匹配的校准集，在目标板上对照同版本 FP32 模型[评估两个阶段](../evaluator/README_cn.md)。
