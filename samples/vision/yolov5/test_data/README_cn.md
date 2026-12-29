[English](README.md) | 简体中文

# YOLOv5 示例输入

<a id="overview"></a>
## 示例数据与标签

这些随仓图片配合已准备的模型，可离线执行目标检测和实例分割推理。OpenCV 将 JPEG 读取为 uint8 BGR HWC 数组。Python 默认在 X5 使用 `bus.jpg`，S 系列使用 `kite.jpg`；分割的 C++ 启动脚本在四板均默认使用 `bus.jpg`。

<a id="directory"></a>
## 目录结构

```text
test_data/
├── bus.jpg       # X5 默认图片 (810×1080)
├── kite.jpg      # S 系列 Python 默认图片 (1352×900)
├── coco_classes.names
├── demo_rdkx5_yolov5s_tag2.0_detect.jpg
├── result.jpg
├── yolov5n_tag_v7.0_detect_640x640_bayese_nv12.png
├── yolov5s_tag_v2.0_detect_640x640_bayese_nv12.png
└── README.md / README_cn.md
```

后四项图像文件为历史检测示意图，不属于 v7.0 分割输出，推理时无需提供。

<a id="source"></a>
## 来源与标注

两张示例图片与[仓库 COCO 示例资源](../../../../datasets/coco/README_cn.md#files)逐字节一致，属于已有随仓图片。本示例未记录原始照片级来源署名与许可；需要独立验证图像权利的分发场景，请使用自己拥有或经许可共享的图像。

标签文件 `coco_classes.names` 包含标准 COCO 模型的 80 个连续类别索引 0–79，每行一个显示名称；部分名称使用 VOC 同义词，详情见仓库 COCO 指南。可视化使用这些显示名称。COCO 评估会把模型索引转换为稀疏的标注类别 ID，并需要官方 val2017 全部 5000 张图及标注，请按[评估指南](../evaluator/README_cn.md)单独准备。

<a id="usage"></a>
## 使用随仓示例

按[模型准备](../model/README_cn.md#segment-preparation)准备本地分割制品，在 X5 板端从仓库根目录执行以下命令。S100、S100P 或 S600 使用对应的目标名称和已准备的制品。也可通过 `--test-img` 指定其他可读取的 BGR 照片。

```bash
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target x5 --variant n-v7.0 --test-img samples/vision/yolov5/test_data/bus.jpg --img-save-path samples/vision/yolov5/test_data/result_seg_python.jpg

cmake -S samples/vision/yolov5/runtime/cpp -B samples/vision/yolov5/runtime/cpp/build/x5 -DYOLOV5_TARGET=x5
cmake --build samples/vision/yolov5/runtime/cpp/build/x5 --parallel
bash samples/vision/yolov5/runtime/cpp/run.sh --task segment --target x5 --variant n-v7.0 --test-img samples/vision/yolov5/test_data/bus.jpg --label-file samples/vision/yolov5/test_data/coco_classes.names --output samples/vision/yolov5/test_data/result_seg_cpp.jpg
```

Python 命令读取随仓图片，打印类别索引、置信度、检测框、掩码尺寸及前景像素数量，将叠加图保存至 `test_data/result_seg_python.jpg`。C++ 命令将输出保存至 `test_data/result_seg_cpp.jpg`。两种命令均以退出码 0 表示成功；使用 `--no-save` 可跳过结果图片保存。这些示例用于可视化冒烟检查；数据集 AP 请使用[全量评估](../evaluator/README_cn.md#command)。
