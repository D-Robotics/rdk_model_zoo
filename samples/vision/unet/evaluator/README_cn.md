[English](README.md) | 简体中文

# UNet 精度评测

`eval_unet.py` 是五个 UNet ResNet 变体的统一精度入口，可以使用同一份
Pascal VOC 图像与标签清单评测 PyTorch 权重文件、浮点 ONNX 或 RDK X5
`bayes-e` `.bin` 模型。

评测脚本会把 RGB 图像和类别索引掩码缩放到 `512x512`，保留 VOC 忽略标签
`255`，对 21 类 logits 执行 `argmax`，并输出 mIoU、Pixel Accuracy 和每类
IoU。每次运行都会把模型和清单哈希写入新的 JSON 报告。

<a id="dataset"></a>
## Manifest 格式

每个非空行包含一个绝对图像路径和一个掩码路径，中间使用单个 Tab 分隔：

```text
/data/VOC2012/JPEGImages/2007_000033.jpg\t/data/VOC2012/SegmentationClass/2007_000033.png
```

VOC 调色板掩码必须按类别索引读取，评测前不能转换为灰度图。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
└── eval_unet.py  # Python 脚本
```

<a id="environment"></a>
## 环境

公共依赖为 Python 3.10+、NumPy、Pillow；PyTorch/ONNX 后端分别另需 torch/onnxruntime。X5 后端另需 OpenCV、PyYAML、配套 SDK，并校验实际 X5 身份与 OS 版本；它复用统一运行时三阶段。训练/ONNX 后端保留原始浮点输入规则。

| Parameter | Default | Meaning |
| --- | --- | --- |
| --model | required |.pth /.onnx /.bin |
| --manifest | required | image TAB 掩码 absolute path pairs |
| --report | required | new JSON path; existing file rejected |
| --backend | auto | suffix detection or pytorch/onnx/x5 |
| --backbone | None | required for.pth or custom-named.bin |
| --limit | None | first N 清单 entries; positive |
| --progress-every | 50 | progress interval |
| --min-miou | 0.0 | write report and return 2 if below threshold |

标准发布文件名可推导骨干；自编译自定义文件名须传 --backbone，和文件名冲突时拒绝。--model 是显式评估输入；报告保存实际模型 digest，已认证下载走模型准备路径。

<a id="command"></a>
## PyTorch 权重文件

在装有 PyTorch 和 Pillow 的开发机上执行：

```bash
# cwd: samples/vision/unet/evaluator
python3 eval_unet.py \
  --model /models/unet_resnet18_voc_best.pth \
  --backbone resnet18 \
  --manifest /data/unet/val.tsv \
  --report /reports/unet_resnet18_pytorch.json \
  --min-miou 0.50
```

## ONNX

在主机评测环境中安装 `onnxruntime` 后执行：

```bash
# cwd: samples/vision/unet/evaluator
python3 eval_unet.py \
  --model /models/unet_resnet18_voc_512x512.onnx \
  --manifest /data/unet/val.tsv \
  --report /reports/unet_resnet18_onnx.json \
  --min-miou 0.50
```

## RDK X5 `.bin`

`.bin` 后端必须在 aarch64 RDK X5 本机运行，并且 RDK OS 不低于 3.5.0。
必须使用板卡系统随附的 X5 `hbm_runtime`，不要从 PyPI 安装其他平台的同名包。
编译模型必须提供一个 packed NV12 输入和一个 21 类 logits 输出。

```bash
# cwd: samples/vision/unet/evaluator
python3 eval_unet.py \
  --model /models/unet_resnet18_voc_512x512_nv12.bin \
  --manifest /data/unet/val.tsv \
  --report /reports/unet_resnet18_x5.json \
  --min-miou 0.50
```

可以用 `--limit` 执行小样本冒烟测试。如果结果低于 `--min-miou`，JSON 报告
仍会正常生成，但程序退出码为 2。

<a id="metrics"></a>
## 指标

mIoU 对 union>0 的类别平均；像素准确率为非 ignore 像素中预测正确比例；class_iou 给出 21 类 IoU。标签 255 忽略，图像与掩码均缩放至 512×512（RGB 双线性、类别掩码最近邻）。与原图分辨率评测不可直接比较；limit 子集也不能替代完整 1449 张记录。

<a id="outputs"></a>
## 输出

新 JSON 保存后端、模型/manifest 哈希、样本数量和 input_contract；运行时保存环境/模型元数据，metrics 保存 miou、pixel_accuracy 和 class_iou；另有 min_miou、passed 和 elapsed_seconds。不序列化内部混淆矩阵。低于门槛仍写报告后退出 2，不能只看文件存在就认定成功。

<a id="reference-results"></a>
## 参考结果

以下数据来自同一份 ResNet18 权重和 Pascal VOC 验证集的全部 1,449 张图片。已发布的 ResNet18 模型可在 RDK X5 上生成掩码与叠加图。

| 后端 | mIoU | Pixel Accuracy |
| --- | ---: | ---: |
| PyTorch FP32 | 0.619695 | 0.911532 |
| ONNX Runtime FP32 | 0.619694 | 0.911532 |
| RDK X5 PTQ | 0.617198 | 0.910332 |

RDK X5 上使用单线程、200 帧和真实 packed NV12 输入时，`hrt_model_exec` 实测
平均延迟 52.72 ms、18.96 FPS。Python 端到端延迟还包含图片解码、预处理、
输出回读和后处理，不能与纯 Runtime 指标直接等同。

### ResNet34/50/101/152 发布结果

四个变体使用相同的完整 1,449 张验证集。PTQ cosine 比较 `bayes-e` 量化输出
与浮点参考。

| Backbone | PyTorch FP32 mIoU | Pixel Accuracy | PTQ 输出 Cosine | 板端 Runtime |
| --- | ---: | ---: | ---: | --- |
| ResNet34 | 0.689319 | 0.930947 | 0.998328 | 待测 |
| ResNet50 | 0.683826 | 0.928404 | 0.995292 | 待测 |
| ResNet101 | 0.709437 | 0.935887 | 0.996384 | 待测 |
| ResNet152 | 0.740002 | 0.942805 | 0.996070 | 待测 |

ResNet50 相较上游权重文件的 0.661483 mIoU 有提升，但没有超过 ResNet34。
完整系列的下载地址和 SHA256 见[模型下载说明](../model/README_cn.md)。

<a id="boundaries"></a>
## 适用范围

评估前准备完整数据集、权重文件、ONNX 和 X5 BIN。PyTorch 使用严格权重加载，ONNX 接收单输入并返回单输出。运行时耗时包含预处理、推理和后处理。
