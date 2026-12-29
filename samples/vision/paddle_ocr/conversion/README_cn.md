[English](README.md) | 简体中文

# PaddleOCR 模型转换

在 x86 Linux 主机的 RDK OpenExplorer（OE）环境中转换模型。按板卡和模型版本选择下表中的配置。

| 目标 | 模型族 | 工具链 / march | 随仓配方 | 必须复现的运行时契约 |
| --- | --- | --- | --- | --- |
| X5 | PP-OCRv3 英文 | `hb_mapper`，`bayes-e`（OE X5 v1.2.8） | `x5/ptq_yamls/*.yaml` | packed NV12 检测器输入；`[1,40,97,1]` 识别器输出 |
| S100 | PP-OCRv6 | `hb_compile`，`nash-e`（S OpenExplore） | `s100/*_configs.yaml` | split NV12 检测器输入；`[1,40,18710]` F32 识别器输出；检测器尾部 `Dequantize` |
| S100 / S100P / S600 | PP-OCRv3 英文 | `hb_compile`，`nash-e` / `nash-m` / `nash-p` | `recipes/ppocrv3-en-*-r02.yaml` | BGR F32 NCHW 输入，识别输出 `[1,40,97]` |

<a id="source-model"></a>
## 源模型

从 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 获取同一版本的检测和识别模型。

- X5 PP-OCRv3 使用英文版 `en_PP-OCRv3_det_infer` 和 `en_PP-OCRv3_rec_infer` 的 ONNX 文件。
- S 系列 PP-OCRv3 使用 `en_PP-OCRv3_det_infer.tar` 和 `en_PP-OCRv3_rec_infer.tar`。解压后，[导出脚本](export_v3.py) 会分别校验程序和参数文件的 SHA-256。
- PP-OCRv3 的预处理和词表对应[上游版本](https://github.com/PaddlePaddle/PaddleOCR/tree/c833dfc9ff04a4bce5749b808c200688b4f7bd3a)。英文词表的 96 个字符含两个空格，加入 blank 后共 97 类。
- S100 PP-OCRv6 使用 Paddle2ONNX opset 19 导出。随仓[词典](../test_data/s100/ppocrv6_dict.txt)加上 blank 和末尾空格，共 18,710 类。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── export_v3.py
├── prepare_v3_calibration.py
├── recipes/
├── converted_targets_20261104.json
├── s100/  # s100 相关文件
├── scripts/  # scripts 相关文件
├── x5/  # x5 相关文件
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="toolchain-targets"></a>
## 工具链与目标

S 系列 PP-OCRv3 使用 S SDK 3.7.0 CPU 镜像，包含 `hb_compile` 3.5.3、HMCT 2.6.5 和 HBDK 4.7.5。

X5（OE X5 v1.2.8）——下载、加载并启动官方镜像：

```bash
wget https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz
docker load -i docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz
docker run -it --rm -v /path/to/rdk_model_zoo:/data openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 /bin/bash
```

或在[地瓜开发者社区](https://forum.d-robotics.cc/t/topic/35229)下载离线 Docker 镜像。

将 `OE_IMAGE` 设为本地 S 系列 OE 镜像名。

S（OpenExplore）——启动匹配的 S 系列 OE 容器，在 `/workspace` 工作：

```bash
sudo docker run -it --rm --network host --shm-size=15g \
  -v "$(pwd)":/workspace --workdir /workspace \
  "$OE_IMAGE" /bin/bash
```

OE 资源入口：<https://developer.d-robotics.cc/rdk_doc/rdk_s/Advanced_development/toolchain_development/overview>。
OE 工具链在线手册：<https://toolchain.d-robotics.cc/>。

`hb_mapper`、`hb_compile`、`hrt_model_exec` 由这些环境提供。随仓
S100 PP-OCRv6 配方使用 `nash-e`；把 `march` 字段改为 `nash-m`（S100P）或
`nash-p`（S600）即可编译其他 S 系列 SoC，输出前缀保持不变。

<a id="export"></a>
## 导出

### S 系列 PP-OCRv3

在仓库根目录执行。主机需安装 PaddlePaddle、Paddle2ONNX、ONNX、ONNX Runtime、NumPy 和 OpenCV。用实际模型目录和至少三张图片替换示例路径，输出目录需为新路径。

导出脚本在 CPU 上比较 Paddle Inference 和 ONNX 的完整输出，使用真实输入和固定随机输入，容差为 `atol=1e-4`、`rtol=1e-3`。

```bash
paddle2onnx --model_dir /path/to/en_PP-OCRv3_det_infer \
  --model_filename inference.pdmodel --params_filename inference.pdiparams \
  --save_file /path/to/raw-det.onnx --opset_version 11
python3 -m samples.vision.paddle_ocr.conversion.export_v3 \
  --role det --model-dir /path/to/en_PP-OCRv3_det_infer \
  --raw-onnx /path/to/raw-det.onnx --image /path/to/real1.jpg \
  --image /path/to/real2.jpg --image /path/to/real3.jpg \
  --output /path/to/fresh/det-export
```

导出识别器时，将 `det` 换成 `rec`，选择识别模型目录和真实单词裁剪图。每个输出目录包含 `model.onnx` 和 `source-parity.json`。

### S100 PP-OCRv6

S100 PP-OCRv6 ONNX 导出（上游 PaddlePaddle；克隆与安装在主机、OE
步骤之前完成，此处涉及联网）：

```bash
git clone https://github.com/PaddlePaddle/PaddleOCR.git
cd PaddleOCR
python3 -m pip install -e .
python3 -m pip install paddle2onnx onnxruntime

# 输出：det_onnx/model_detv6.onnx 与 rec_onnx/model_recv6.onnx
paddle2onnx --model_dir ./inference/PP-OCRv6_det_infer \
  --model_filename inference.pdmodel \
  --params_filename inference.pdiparams \
  --save_file ./inference/det_onnx/model_detv6.onnx \
  --opset_version 19 \
  --enable_onnx_checker True

paddle2onnx --model_dir ./inference/PP-OCRv6_rec_infer \
  --model_filename inference.pdmodel \
  --params_filename inference.pdiparams \
  --save_file ./inference/rec_onnx/model_recv6.onnx \
  --opset_version 19 \
  --enable_onnx_checker True
```

把结果复制到 S100 YAML 期望的路径（或只修改文档声明的
`onnx_model` 字段）：`conversion/onnx/model_detv6.onnx` 与
`conversion/onnx/model_recv6.onnx`。

### X5 PP-OCRv3

将上游的 `en_PP-OCRv3_det_infer.onnx` 和 `en_PP-OCRv3_rec_infer.onnx` 放到 `conversion/x5/`。

<a id="calibration"></a>
## 校准

### S 系列 PP-OCRv3

从仓库根目录运行。检测器使用 CTW1500 训练集中的 100 张不同图像，识别器使用按标注裁剪的单词图。脚本以随机种子 42 抽样。识别器请改用 `--role rec` 和独立的输入、输出目录。

```bash
python3 -m samples.vision.paddle_ocr.conversion.prepare_v3_calibration \
  --role det --images /path/to/real-det-images \
  --output /path/to/fresh/det-calibration --count 100
```

校准和推理共用 [BGR 预处理](../runtime/python/preprocess_v3.py)，每个模型接收一个归一化的 F32 NCHW `featuremap` 张量。

- 检测器用双线性插值缩放到 640×640，除以 255 后按 ImageNet 均值和标准差归一化，输出 `[1,1,640,640]`。
- 识别器按比例缩放到高 48、宽不超过 320，计算 `(pixel/255-0.5)/0.5` 后在右侧补零，输出 `[1,40,97]`。

### X5 PP-OCRv3 和 S100 PP-OCRv6

识别器合适的校准语料是
[ICDAR2019-LSVT 数据集](https://ai.baidu.com/broad/introduction?dataset=lsvt)
（45 万张中文街景图：5 万张全标注 bbox+文本、40 万张弱标注仅文本；
[下载](https://ai.baidu.com/broad/download?dataset=lsvt)）。来自部署
领域的任意代表性图像集均可。

随仓辅助脚本把一个 BGR 图像目录转成随仓配方期望的输入张量（不转换
模型、不联网）。在 `samples/vision/paddle_ocr/conversion` 下执行：

```bash
# X5 hb_mapper：两个独立空目录避免检测/识别张量混淆；先把 det/rec
# YAML 的 cal_data_dir 指向它们。
python3 scripts/prepare_calibration.py \
  --images /data/calibration/images --output ./x5/calibration_data_detector \
  --target x5 --stage detector
python3 scripts/prepare_calibration.py \
  --images /data/recognition/crops --output ./x5/calibration_data_recognizer \
  --target x5 --stage recognizer

# S100 hb_compile：这两个输出即随仓 YAML 中的 ../calibration_data 与
# ../calibration_data_rec_new/cropped_images_npy。
python3 scripts/prepare_calibration.py \
  --images /data/calibration/images --output ./calibration_data \
  --target s100 --stage detector
python3 scripts/prepare_calibration.py \
  --images /data/recognition/crops \
  --output ./calibration_data_rec_new/cropped_images_npy \
  --target s100 --stage recognizer
```

检测器张量缩放到 640×640 RGB float32；识别器张量缩放到 320×48
RGB float32、值域 `[0,1]`，对应运行时的 `no_preprocess` 输入。X5
输出扩展名 `.rgbchw`，S100 为 `.npy`。每个阶段使用独立的空输出目录，图像和文字裁剪图应覆盖实际部署场景。

<a id="compile"></a>
## 编译

### S 系列 PP-OCRv3

每个板卡和阶段使用独立目录。将导出的 `model.onnx`、对应的 `calibration/` 目录和 [recipes](recipes/) 下匹配的 YAML 放在一起。以下示例在 S100 检测器目录中执行。

```bash
hb_compile -c ppocrv3-en-det-s100-r02.yaml
```

识别器选用 `rec` 配方。按板卡选择 `s100`、`s100p` 或 `s600` 文件。配置采用 INT16 PTQ、`max_percentile: 0.9999`、O1、单核和两个编译任务。输出为 `output/*.hbm`。

### X5 PP-OCRv3 和 S100 PP-OCRv6

X5 PP-OCRv3：在 OE X5 v1.2.8 环境内、放置好两个 ONNX 文件与校准
目录后，于 `conversion/x5` 执行（输出：`model_output/*.bin`；成功：
`hb_mapper` 退出码 0）：

```bash
hb_mapper checker --model-type onnx --march bayes-e \
  --model ./en_PP-OCRv3_det_infer.onnx
hb_mapper checker --model-type onnx --march bayes-e \
  --model ./en_PP-OCRv3_rec_infer.onnx

hb_mapper makertbin --model-type onnx \
  --config ptq_yamls/paddleocr_det_config.yaml
hb_mapper makertbin --model-type onnx \
  --config ptq_yamls/paddleocr_rec_config.yaml
```

生成文件名：

```text
model_output/en_PP-OCRv3_det_infer-deploy_640x640_nv12.bin
model_output/en_PP-OCRv3_rec_infer-deploy_48x320_rgb.bin
```

检测器 YAML 保留观测到的 RGB mean/scales、`nv12` 运行时输入、
`bayes-e` 与 O3 编译级别；识别器 YAML 保留 `featuremap`
NCHW/no-preprocess 与三处观测到的 `p2o.Softmax.*` int16 节点映射。

S100 PP-OCRv6：在 S OpenExplore 环境内、于 `conversion/s100` 执行
（输出：`model_output/*.hbm`；成功：`hb_compile` 退出码 0）：

```bash
hb_compile -c paddleocr_det_configs.yaml
hb_compile -c paddleocr_rec_configs.yaml
```

生成文件名：

```text
model_output/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm
model_output/PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm
```

检测器配方保留尾部 `Dequantize` 节点——**不要**设置
`remove_node_type: "Dequantize"`：运行时把 `fetch_name_0` 当作 F32
概率图直接阈值化，删除该节点会改变契约。识别器保留三处
`p2o.Softmax.*` int16 节点映射与 `set_all_nodes_int16`；其类别数必须
与随仓词典加 blank、末尾空格保持对齐。

为其他 S 系列 SoC 编译 S 配方时，改 YAML 中的 `march`：

| 目标平台 | `march` | 输出前缀不变 |
| --- | --- | --- |
| RDK S100 | `nash-e` | `PP-OCRv6_*-deploy_*` |
| RDK S100P | `nash-m` | `PP-OCRv6_*-deploy_*` |
| RDK S600 | `nash-p` | `PP-OCRv6_*-deploy_*` |

性能测试命令见[参考结果](../evaluator/README_cn.md#reference-results)。

<a id="validation"></a>
## 转换后验证

逐一检查生成的模型文件。

```bash
hrt_model_exec model_info --model_file \
  model_output/en_PP-OCRv3_det_infer-deploy_640x640_nv12.bin
hrt_model_exec model_info --model_file \
  model_output/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm
```

对照[阶段 I/O](../runtime/python/README_cn.md#stage-io)核对张量名称、形状和数据类型，再按[运行说明](../runtime/python/README_cn.md#usage)传入两个模型的 ID 和路径，在目标板上运行随仓测试图。

<a id="artifacts"></a>
## 产物

| 阶段 | 需保留的产物 |
| --- | --- |
| export | 两个 `.onnx` 文件、导出命令/版本（S100）、上游 release 身份（X5） |
| calibration | 校准目录、图像来源与辅助脚本调用 |
| checker | `hb_mapper checker` 命令与日志 |
| compile | 所用 YAML、OE 版本/镜像 tag、`model_output/` 清单 |
| deployment | [编译](#compile)列出的 BIN 和 HBM 文件 |
| validation | `hrt_model_exec model_info` 输出、板端运行命令、预测结果 |

<a id="known-gaps"></a>
## 补充准备

- 从上游发布包获取 X5 所需的 ONNX 文件，按目标板卡选择 `march`。
- 准备与部署场景相符的图像和文字裁剪图。S 系列 PP-OCRv3 的模型名、输入输出及校验值见[模型信息](converted_targets_20261104.json)。
