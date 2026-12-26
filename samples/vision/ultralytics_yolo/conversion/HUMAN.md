# YOLOv8-Human raw export (experimental)

Use an isolated Python 3.10 environment with torch 2.5.1, ultralytics 8.4.153,
onnx 1.16.2, onnxruntime 1.19.2, OpenCV and NumPy. From this directory,
supply an image and an original [v8.4.0 checkpoint](https://github.com/ultralytics/assets/releases/tag/v8.4.0)
named yolov8{n,s,m,l,x}-human.pt. The output directory must be new.

```bash
python export_human.py --weights yolov8n-human.pt --image frame.jpg --opset 11 --output human-n-11
```

Use opset 11 for X5 preparation and 17 for S-series preparation. The script
checks the file name and SHA-256 before loading trusted pickle data. It
substitutes compatible containers for missing historical classes and calls
the stored cv2 through cv8 layers directly at strides 8, 16 and 32.
Input is RGB float32 NCHW 1×3×640×640, letterboxed with 114 and scaled by
1/255. Each stride has seven outputs with 64, 1, 16, 16, 16, 2 and 6 channels.
The script compares all 21 outputs with the reconstructed PyTorch graph on
the image and its horizontal flip (atol and rtol 0.001) before saving
human.onnx and manifest.json.

This verifies tensor conversion only. Original HumanDetect decoding,
attribute labels and evaluation data are still needed for task accuracy.
No runtime registration or board benchmark is included.

## 中文说明

按上例提供官方原始权重和一张验证图片。脚本先核对权重摘要，再逐尺度导出
七个卷积分支。原图和水平翻转输入的全部 21 个张量通过校验后才保存结果。
原始属性解码、类别定义和评测数据仍待核实，请勿将导出结果作为板端支持或精度结论。

## Calibration for raw output validation

Use a separate calibration split. From this directory, run the following in the
export environment, then copy the resulting directory and ONNX graph into
the matching OpenExplore container.

```bash
python prepare_human_calibration.py --source calibration-jpegs --output human-cal
```

The exporter rounds resized dimensions before padding with 114. The generic
mapper truncates them in letterbox mode. To preserve the exporter's geometry,
the helper writes lossless 640×640 PNGs and verifies that decoding them
reproduces the original float32 input exactly. The manifest records hashes
of the source, PNG and RGB NCHW float32 bytes before and after normalization.

```bash
python mapper.py --platform x5 --onnx human-n-11/human.onnx \
  --cal-images human-cal/images --cal-sample false --calibration-resize stretch \
  --ws work-x5 --output-dir models-x5 --jobs 2 --save-cache
```

For S100, S100P or S600, use `s100`, `s100p` or `s600` and the opset 17 graph.
Give each run a separate workspace and output directory. Stretch preserves the
already padded 640×640 geometry. Compare X5 calibration files against
`rgbchw_sha256` and the loaded S-series arrays against `normalized_sha256`.
The latter digest excludes the NumPy header. Raw output checks cannot establish
attribute accuracy without the original label definitions and decoder.

## 原始输出校准

使用独立的校准集。第一条命令按导出器的四舍五入规则缩放，以 114 补边，
将 640×640 图像保存为无损 PNG，并检查读回后与原始浮点输入逐元素一致。
第二条命令在对应工具链容器内运行。输入已补边，选择 stretch 保持尺寸，
避免重复执行向下取整的缩放。X5 使用 opset 11，S100、S100P、S600
使用 opset 17 并分别指定平台、工作区和输出目录。X5 校准文件直接核对
`rgbchw_sha256`。S 系列先加载数组，再核对不含文件头的 `normalized_sha256`。

## Capture raw tensors

At the repository root, use the same pre-letterboxed 640×640 PNG for both
captures. Prepare a held-out image with the calibration helper in a separate
directory. Keep the validation input outside the compiler calibration set.

```bash
python -m samples.vision.ultralytics_yolo.evaluator.human_raw \
  --target onnx --model human-n-11/human.onnx --image validation/images/00000.png --output host-raw
python -m samples.vision.ultralytics_yolo.evaluator.human_raw \
  --target x5 --model /models/human.bin --image validation/images/00000.png --output board-raw
```

For S-series boards, use the corresponding target and HBM file. The board
path uses NV12. Check the image digest in both capture.json files before
comparing the 21 arrays in branches.npz. Integer tensors require a valid
scale descriptor. When the compiler renames outputs, pass a verified JSON
object via `--roles` mapping all 21 ONNX names to physical output names.
At each stride, cv4, cv5 and cv6 all have 16 channels. Shapes alone cannot
identify those branches. This tool records tensors in NCHW float32 order
before attribute decoding.

## 采集原始张量

在仓库根目录执行上述命令。单独准备验证图，用相同的预处理脚本生成
640×640 PNG，验证图不能进入校准集。S 系列使用对应平台参数和 HBM
文件。板端使用 NV12 输入。先比对两份 capture.json 的图像摘要，再逐项
核对 branches.npz 中的 21 个 NCHW 浮点张量。整数输出必须具有有效的
量化尺度。若输出被改名，使用 `--roles` 指向已核对的 JSON 文件，提供
全部 21 个 ONNX 输出名到物理输出名的一一映射。每个尺度的 cv4、cv5、
cv6 均为 16 通道，不能仅凭形状确定对应关系。
