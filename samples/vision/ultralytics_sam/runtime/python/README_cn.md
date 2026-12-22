# 单图推理

框用原图 XYXY 像素坐标。同图多框时复用 BoxPipeline.encode 的结果，逐框调用 decode。板端安装 RDK Python 运行时与 ONNX Runtime，追加 --target s100 --compiled PATH_TO_HBM，按实际平台替换目标和文件。quality 为解码器估计值。PNG 路径须未被占用。

```bash
python samples/vision/ultralytics_sam/evaluator/check_box.py --model export --image "$COCO/val2017/000000000139.jpg" --box 7.03 167.76 156.35 262.63 --output mask.png
```

此对照工具使用本地导出图。待模型制品和发布清单核验完成后再提供正式入口与自动下载。
