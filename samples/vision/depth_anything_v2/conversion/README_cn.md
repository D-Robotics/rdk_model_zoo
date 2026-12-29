[English](README.md) | 简体中文

# 转换：历史记录与公开 Small

<a id="source-model"></a>
## 源模型

历史 `depth_any.hbm` 仍缺匹配的权重/编码器身份、上游版本及导出脚本。下面保留其来源记录；本页末尾另列固定身份的公开 Small 独立转换流程。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── export_small.py  # 固定公开 Small 导出与主机数值对照
├── prepare_calibration.py  # 已核验图片转校准张量
├── recipes/  # Small S100 PTQ 配置
├── licenses/  # 上游许可证
├── small_518x686_o1.provenance.json  # Verified O1 conversion identity
├── UPSTREAM_NOTICE.md  # Small 源码与权重身份
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="toolchain-targets"></a>
## 工具链与目标

源说明使用 x86 Linux 上的 S100 OpenExplore 和 int16 量化，没有固定 Docker、
开发包或编译器版本。参考入口：[OE 环境](https://developer.d-robotics.cc/rdk_doc/rdk_s/Advanced_development/toolchain_development/overview)
和[工具链手册](https://toolchain.d-robotics.cc/)。历史模型适用于 S100。S100P 和 S600 请使用下方各自的 Small 配方。

<a id="export"></a>
## 已记录的 ONNX 边界

输入 RGB NCHW `[1,3,518,686]`，输出深度 `[1,518,686]`。运行时要求公开 IO 为
float32。源图包含 Add、Conv、Mul、MatMul 和注意力中的 Softmax，但这些事实
不能确定导出选项。

![源 ONNX IO](../test_data/readme_img/image-3.png)
![源 ONNX 图](../test_data/readme_img/image-1.png)

历史制品的权重、代码和导出选项缺失，故不提供其复现命令。取得后应先核对名称、布局、动态轴
和归一化边界是否符合运行时绑定，再编译。

<a id="calibration"></a>
## 校准

源未提供校准图片、数量、随机种子、变换脚本或前处理配置。运行时实际先最近邻
拉伸，再按像素 RGB 做 epsilon1e-5 的 z-score，注释所说的 ImageNet 均值不符。
校准配方本身未随附；使用前确认校准数据是否已含同一归一化，避免二次处理。
可选 letterbox 属于不同评估协议。

<a id="compile"></a>
## 编译

编译前准备编译器版本、march、ONNX、输入布局和类型、归一化配置、校准集及量化配置。历史制品的编译 YAML 和执行脚本仍需按所用 OpenExplorer 版本补齐。保存编译日志和生成模型的摘要。

<a id="validation"></a>
## 验证与参考记录相似度

源称多数算子相似度大于.99，最终量化相似度约.999；没有提供统计口径、数据集和
可复现原始日志。这是量化相似度记录，不是数据集深度精度。

![源量化记录](../test_data/readme_img/image-4.png)

真实复现需要一致的浮点/量化输入、原始输出形状和值、明确相对深度指标，以及软件/
制品身份。先比较浮点数组，再做逐图显示归一化。图内 int16 不能推断公开输出
数据类型。

<a id="artifacts"></a>
## 制品

现有清单制品为 `model/s100/depth_any.hbm`，发布者 SHA-256 未知。显式下载和路径
选择见[模型说明](../model/README_cn.md)。本地摘要识别字节，不能补全发布者来源。
新生成模型需绑定其实际元数据；归一化、布局与深度语义以实际元数据比对为准。

<a id="known-gaps"></a>
## 补充准备

`depth_any.hbm` 仍缺少 checkpoint/encoder 身份、上游版本、导出代码/选项、ONNX 摘要、校准数据/
变换、编译镜像/版本、编译配置、原始相似度日志及真实板测。收集这些输入是形成
可复现配方的前提。不提供 C++ 转换路径或额外目标。

## 公开 Small 518x686 转换

独立的公开 Small 图使用官方 Small（`vits`）权重，不将它认作历史 `depth_any.hbm`。源码固定为 [a561b849](https://github.com/DepthAnything/Depth-Anything-V2/tree/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf)，权重固定为 [Hugging Face revision 03876f8](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/tree/03876f8651c73a60fe4c2c48294e09fcb6838fcf)。Small 源码与权重适用 Apache-2.0；不能将此许可推及 Base/Large/Giant。外部源码目录须保留上游 LICENSE。

权重 SHA-256 为 `715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378`。`export_small.py` 校验源码版本和权重，严格加载后导出静态 opset-17 ONNX。脚本用真实图片和随机种子 42 生成的输入检查 PyTorch 与 ORT 输出的有限性及一致性。

输入为归一化 RGB float32 `[1,3,518,686]`，输出为相对深度 float32 `[1,518,686]`。该规格使用固定尺寸的双三次插值拉伸，上游 `infer_image` 则保持宽高比。

在已有依赖的主机环境建立新 run 目录：

```bash
python samples/vision/depth_anything_v2/conversion/export_small.py \
  --source /work/Depth-Anything-V2 --checkpoint /work/depth_anything_v2_vits.pth \
  --image /work/calibration/000000004478.jpg --output-dir /work/depth-run/output/export
python samples/vision/depth_anything_v2/conversion/prepare_calibration.py \
  --images /work/calibration --output-dir /work/depth-run/input/calibration
cp samples/vision/depth_anything_v2/conversion/recipes/small_518x686_nashe_o1.yaml \
  /work/depth-run/input/compile.yaml
```

图片目录须含已核验 `manifest.json`（`count`、`seed`、`dataset`、含文件名和 SHA-256 的 `images`）。前处理：BGR 转 RGB float64/255，cubic 拉伸到 518x686，按 ImageNet mean `[0.485,0.456,0.406]`、std `[0.229,0.224,0.225]` 归一化，转 float32 NCHW。逐图保留来源和张量摘要，不复用分类输入张量。

使用已经准备好的 S 工具链镜像，将新 run 目录挂载进去：

```bash
docker run --rm -it --gpus all --cpus 4 --memory 24g --network none \
  -v /work/depth-run:/work/depth-run -w /work/depth-run \
  --entrypoint /bin/bash \
  registry.d-robotics.cc/deliver/ai_toolchain_ubuntu_22_s100_s600_gpu:v3.7.0
```

在该容器中执行独立 O1 配方，并保留完整官方模板：

```bash
export HBTL_THREAD_NUM=2
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export NVIDIA_TF32_OVERRIDE=0
hb_config_generator -f -m output/export/depth_anything_v2_small_518x686.onnx --march nash-e
# 上一步已将独立 O1 配方复制进本次新运行目录。
hb_compile -c input/compile.yaml
hb_model_info output/compiled/depth_anything_v2_small_518x686_nashe_20261102_o1.hbm
```

O1 配方使用 nash-e、featuremap 输入输出、图外归一化、内部 int16 和两个编译任务。输出前缀以 `_o1` 结尾。请用 `small_518x686_nashe_o1.yaml` 构建发布规格，`small_518x686_nashe.yaml` 对应未完成的 O2 配方。

- 导出环境为 Torch 2.8.0+cu128、ONNX 1.17.0、ORT 1.19.2、NumPy 2.2.6、OpenCV 4.11.0。S 工具链包含 HMCT 2.6.5、HBDK 4.7.5、hb_compile 3.5.3。
- 使用 `registry.d-robotics.cc/deliver/ai_toolchain_ubuntu_22_s100_s600_gpu:v3.7.0` 镜像时，映射 GPU 并在进程启动前设置 `NVIDIA_TF32_OVERRIDE=0`。RTX 3070 默认启用 TF32 时超出容差，关闭后通过 `rtol=atol=1e-3` 检查。

导出器执行独立 ONNX checker；完整 `hb_compile -c` 也会在 PTQ 前验证模型与输入配置。独立 `hb_compile -m ... --march nash-e` 属于使用随机固定阈值的额外诊断，不是真实校准。其未完成状态须与完整编译器结果分别记录。

- 给容器分配 24 GiB 内存和 4 个 CPU 核，设置 `--gpus all`。使用 8 GiB 内存时，校准后出现内存不足。
- 在工具启动前设置环境变量。单独设置 `OMP_NUM_THREADS=2` 时，HBTL 仍使用 16 个线程。加入 `HBTL_THREAD_NUM=2` 后降为 2 个线程。保留 `PASSIVE`、零自旋和禁用 TF32 的设置。

以上命令从源码和真实校准图片开始构建。发布版 O1 复用了 O2 完成 PTQ 和 NodeInfo 后的 BC，仅将后端优化级别从 2 改为 1 并调整输出前缀。源码摘要、200 张图片的量化记录和单图主机对照见[转换记录](small_518x686_o1.provenance.json)。

## S 系列转换规格

每个目标使用自己的 PTQ、BC、完整 NodeInfo 和最终 OE。内部 INT16 配置不能替代实际公共 dtype；运行时按模型元数据绑定 float32 输出。具体配方及 SHA 见 [converted_targets_20261103.json](converted_targets_20261103.json)。

- `s100p / small-518x686-int16-20261103-o1 / model`: [small_518x686_int16_20261103_o1_s100p_model.yaml](recipes/small_518x686_int16_20261103_o1_s100p_model.yaml)
- `s600 / small-518x686-int16-20261103-o1 / model`: [small_518x686_int16_20261103_o1_s600_model.yaml](recipes/small_518x686_int16_20261103_o1_s600_model.yaml)

原始浮点门禁的阈值、真实输入和 checkpoint 绑定保持不变。编译估算及首条校准输入的 NodeInfo 诊断不作为数据集精度或板端性能。
