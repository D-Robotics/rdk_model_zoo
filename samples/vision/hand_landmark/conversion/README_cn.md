[English](README.md) | 简体中文

# 模型导出与编译

<a id="source-model"></a>
## 源模型

[MediaPipe v1 任务包](UPSTREAM_NOTICE.md)包含两份 float16 TFLite 权重。导出前核对任务包及各文件的 SHA-256。

<a id="directory"></a>
## 目录结构

`export.py` 生成 FP32 图，`prepare.py` 写入校准张量及对应 YAML，`x5_palm.py` 负责 X5 手掌 PReLU 斜率拆分与核验，`UPSTREAM_NOTICE.md` 记录上游 MediaPipe 许可与来源信息。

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

以下命令从仓库根目录执行。主机 FP32 快速体验使用 Python 3.11 虚拟环境。

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
python3 -m pip install numpy==1.26.4 onnx==1.16.2 onnxruntime==1.19.2 tflite==2.18.0 tflite-runtime==2.14.0 opencv-python-headless==4.10.0.84 PyYAML
python3 -m samples.vision.hand_landmark.conversion.export --output-dir "$O"
```

导出时折叠反量化，卷积使用固定填充参数，通道 Pad 改用 Concat。移除世界坐标头，掌框后处理留在 CPU。两种 opset 均使用 [0,1] RGB float32 NCHW。每图用两个固定种子输入逐头对照 TFLite，容差 atol=0.001、rtol=0.0001。各头误差与哈希见 `manifest.json`。

### X5 手掌 PReLU 量化

在独立目录导出 X5 专用 opset 11 图。Mapper 1.24.3 可能将绝对值超过最大正斜率的负 PReLU 系数变为正值。对这些通道，先使用正斜率 4 再使用原斜率的四分之一，其余通道先使用 1。两次运算保持浮点函数不变。`split-dense` 还将四处步长为 2 的深度卷积等价改写为对角权重卷积，减小 INT8 回退的影响。可选 `split` 单独验证斜率拆分。默认 `original` 保留原导出行为。

使用已有场景及裁剪目录，保持关键点模型不变。将以下生成的 X5 目录挂载到 Mapper 环境，在其 x5 子目录中执行手掌编译命令。

```bash
D="$O/x5-palm"
python3 -m samples.vision.hand_landmark.conversion.export --output-dir "$D" --x5-palm split-dense
python3 -m samples.vision.hand_landmark.conversion.prepare --target x5 --output-dir "$D" --scenes "$O/scenes" --crops "$O/crops" --palm-int16
```

```bash
hb_mapper makertbin --model-type onnx -c palm.yaml
```

编译完成后回到主机仓库根目录，检查各通道的量化斜率符号。该检查不能替代真机配对评测。

```bash
python3 -m samples.vision.hand_landmark.conversion.x5_palm --reference "$D/palm_11.onnx" --quantized "$D/x5/palm/palm_quantized_model.onnx"
```

<a id="calibration"></a>
## 校准

在 `$O` 下准备独立于评测集的图像目录，`scenes` 放完整场景，`crops` 放已摆正的正方形手部裁剪图。使用目录内全部 JPEG/PNG，每目录至少一张，建议各准备 100 张以上代表性图像。T 可选 x5、s100、s100p 或 s600。

要匹配已发布模型的图和精度配置，X5 导出时添加 `--x5-palm split-dense`，生成配方时仅添加 `--palm-int16`，关键点模型保持原版。S 系列使用原始 opset 17 导出，在生成配方时添加 `--palm-int16 --landmark-int16`。两者都使用 max 校准。下方基础命令使用工具链默认精度。更换校准图会改变制品。

```bash
T=x5
python3 -m samples.vision.hand_landmark.conversion.prepare --output-dir "$O" --target "$T" --scenes "$O/scenes" --crops "$O/crops"
```

max 校准读取 RGB CHW float32。X5 校准包含输入适配，数据范围为 [0,255]。S 系列先校准原图，数据范围为 [0,1]。两端运行时均对相机像素执行 1/255 缩放。另建目录并追加 `--coord-int16` 可仅将 `landmarks_conv` 输出设为 INT16。对外接口仍为 float32。

在独立输出目录中附加 `--palm-calibration kl` 可仅对手掌检测器使用 KL 校准。两阶段默认均采用 max。对比时固定关键点制品，校准图和评测图分开保存。

在独立目录中使用 `--palm-int16` 可请求将手掌网络中间 Conv、PRelu 和 Add 输出设为 INT16。四个 SSD 投影层保持工具链默认精度。编译器可能将不支持的节点回退到 INT8，请检查编译日志及实际节点类型。默认 max 校准下可单独替换手掌模型并保留原关键点模型，复测整条流水线及多手场景。

加上 `--landmark-int16` 可对关键点网络的中间特征也请求 INT16，三个输出投影保持默认精度。只有显式添加 `--coord-int16` 才同时指定坐标投影。两种中间特征选项都需要 ONNX Python 包，可能增加制品大小和推理延迟。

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

在编译目录检查 X5 连续或 S 分平面 NV12，以及两个或三个浮点输出。再执行 [Python 指南](../runtime/python/README_cn.md)中的板端命令。

```bash
ext=hbm
if [ "$T" = x5 ]; then ext=bin; fi
for stage in palm landmark; do hrt_model_exec model_info --model_file "$stage/$stage.$ext"; done
```

<a id="artifacts"></a>
## 产物

默认双模型可从 OSS 下载或自行编译。以下路径相对于 `$O`。使用同一张双手图的 12 张增强图校准 Palm，用两个裁剪区域校准 Landmark。更换模型时请换用空目录。未提供可公开的全量精度结论。部署前请参考[配对评测协议](../evaluator/README_cn.md)。

X5 使用 `palm_11.onnx` 和 `landmark_11.onnx`，S 使用 `palm_17.onnx` 和 `landmark_17.onnx`。最终路径见板卡表。

<a id="known-gaps"></a>
## 部署前提

部署前须自备代表性校准集，并在目标板上评估两阶段结果。
