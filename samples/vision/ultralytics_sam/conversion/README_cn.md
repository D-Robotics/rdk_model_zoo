# 导出与校准

按 checkpoints.json 核对权重。每个平台使用独立目录。X5 用 opset 11 和 x5 校准目录，S100、S100P、S600 用 17 和 s 目录。导出时用两个框对照原生预测。保留与编译编码器配套的清单和解码器。TRAIN 指向至少 32 张训练图。在对应 OE 环境用 hb_mapper makertbin（X5）或 hb_compile（S 系列）编译。部署前检查算子分配及板端精度。

```bash
src=samples/vision/ultralytics_sam/conversion
python "$src/export.py" --weights sam2.1_t.pt --image "$COCO/val2017/000000000139.jpg" --box 7.03 167.76 156.35 262.63 --opset 17 --output export
python "$src/calibrate.py" --source "$TRAIN" --output tensors
mkdir calibration
ln -s ../tensors/s calibration/image
python "$src/recipe.py" --platform s100 --export export > config.yaml
hb_compile --config config.yaml
```

## 交互式解码器尺寸核验

在仓库根目录安装导出依赖和 Ultralytics 8.4.153 后，运行 `python -m unittest samples.vision.ultralytics_sam.conversion.tests.test_interactive_decoder`。测试使用随机特征和初始化参数，对比原生掩码头、单框解码器与 ONNX Runtime（opset 11、17）。SAM 2 输入为 1024，特征图为 64 × 64。SAM 3 交互式架构输入为 1008，特征图为 72 × 72。

此测试只验证解码接口。现有发布导出流程和运行时仍针对原有 1024 输入模型。[SAM 3 和 3.1 权重](https://docs.ultralytics.com/models/sam-3/)需分别申请访问权限。两份权重均未实测，图像编码、概念提示和视频跟踪仍待验证。
