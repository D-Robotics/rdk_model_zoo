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
