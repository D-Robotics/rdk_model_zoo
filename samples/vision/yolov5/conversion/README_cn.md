[English](README.md) | 简体中文

# YOLOv5 转换

## 固定版本的原生公开模型准备（2026-11-02）

`prepare_native.py` 支持官方 `s-v2.0`、`n-v7.0`，验证源码提交和观察到的 checkpoint SHA-256。先捕获原模型三个 raw head，再仅为导出替换为 NHWC head，并断言二者逐元素相同。三张真实校准图和一份固定随机输入需通过有限值及原模型/ORT 对照（`atol=1e-4`，`rtol=1e-3`）。ONNX 固定 opset 11，输入 `images` `[1,3,640,640]`，输出 `small/medium/big` 为 `[1,80,80,255]`、`[1,40,40,255]`、`[1,20,20,255]`；不包含 sigmoid、decode 或 NMS。

| profile | official commit | observed checkpoint SHA-256 |
|---|---|---|
| s-v2.0 | `2a149a48d65bf4d358d4289058ef6066cda8c7c9` | `9713ecb6fb0ff7af408e280599232bc18bbed32a2cdce956eac003b11a123eb3` |
| n-v7.0 | `915bbf294bb74c859f0b41f1c23bc395014ea679` | `4f180cf23ba0717ada0badd6c685026d73d48f184d00fc159c2641284b2ac0a3` |

使用下方历史步骤中的官方 release 下载 URL 与匹配源码提交。发布方未提供 SHA-256，上述观察摘要固定本次下载字节。两个固定提交的源码均包含 GPL-3.0；保留该 LICENSE 和源码身份，并随相关 release 权重与转换制品提供来源。本仓库辅助代码的 Apache-2.0 不替代上游条款。

在独立导出环境运行：PyTorch 2.8.0、torchvision 0.23.0、ONNX 1.17.0、ORT 1.19.2，以及上游需要的导入。实际缺少的依赖已在单独 venv 中补为 pandas 2.2.3、IPython 8.37.0、seaborn 0.13.2、tqdm 4.70.1；不需要重装 Torch/CUDA。

```bash
python3 samples/vision/yolov5/conversion/prepare_native.py calibrate \
  --images /work/coco-train2017-seed42-200 --output /work/v5-calibration
python3 samples/vision/yolov5/conversion/prepare_native.py export \
  --source /work/yolov5-v2 --checkpoint /work/yolov5s-v2.0.pt \
  --variant s-v2.0 --calibration /work/v5-calibration --output /work/export-v2s
python3 samples/vision/yolov5/conversion/prepare_native.py export \
  --source /work/yolov5-v7 --checkpoint /work/yolov5n-v7.0.pt \
  --variant n-v7.0 --calibration /work/v5-calibration --output /work/export-v7n
```

每个输出目录必须全新。校准图的 `manifest.json` 包含 200 张、seed42 和 `images[].name/sha256`，每张摘要均核验。直接复用 Runtime 的 X5 `resized_image(..., resize_type=0)`（INTER_NEAREST），生成 RGB float32 NCHW 0–255；YAML 中仅执行一次 `/255`。NV12 配置使用 BT.601 video range，与 Runtime 的 OpenCV I420/NV12 转换一致。校准和导出分开执行，避免上游和仓库各自的 `utils` 包冲突。

准备阶段生成 ONNX、`export-report.json` 和新的 X5 `config.yaml`，不编译、登记或发布。新输出前缀含 `native`、`20261102`，不覆盖历史制品。下方历史示例和指标保留原身份。

## S100 / S600 校准和完整配置

新原生规格在 S 上保持 640×640 和三个 raw head。S 校准使用已除以 255 的 RGB float32 NCHW `.npy`，与原始 ONNX 输入一致；YAML scale 用于另一条 NV12 Runtime 输入路径，不能对校准数据重复归一化。

```bash
python3 samples/vision/yolov5/conversion/prepare_s.py calibrate \
  --source-manifest /work/v5-calibration/calibration-manifest.json \
  --output /work/v5-calibration-s
# 在已准备的 S OpenExplorer 3.7.0 环境和全新 input 目录中：
hb_config_generator -f -m /work/export-v7n/model.onnx --march nash-e
python3 samples/vision/yolov5/conversion/prepare_s.py configure \
  --template full_compile_config.yaml --onnx /work/export-v7n/model.onnx \
  --calibration /work/v5-calibration-s --working /work/v5-s100/output \
  --output /work/v5-s100/compile.yaml --target s100 --variant n-v7.0
hb_compile -c /work/v5-s100/compile.yaml
```

S600 单独用 `--march nash-p` 生成完整模板，再配置 `--target s600`；v2s 使用对应 ONNX 和 `--variant s-v2.0`。每项保存生成器原始模板与最终配置。使用标准 PTQ 默认精度、O2、单 BPU 核、两个编译进程。最终 HBM 必须为分离 uint8 NV12 Y `[1,640,640,1]`、UV `[1,320,320,2]`，输出为三个 NHWC float32 raw head。逐目标以 `hb_model_info` 核实架构和 IO。新 F32 输出使用 `raw_f32`，不再乘量化参数。旧 S `x-672` 和历史 C++ S32 适配保留；新 S 规格走 Python Runtime。

<a id="source-model"></a>

## 源模型

X5 源转换 Ultralytics YOLOv5 `v2.0` 与 `v7.0` 分支模型及匹配的预训练权重：

- v2.0：[分支](https://github.com/ultralytics/yolov5/tree/v2.0)，权重 `yolov5s_tag2.0.pt`
- v7.0：[分支](https://github.com/ultralytics/yolov5/tree/v7.0)，权重 `yolov5n.pt`

上游 commit 未锁定，本示例也不附带 exporter 脚本或权重文件；下文的分支/权重配对和检测头修改即源流程。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── UPSTREAM_NOTICE.md  # 上游仓库与许可说明
├── licenses/  # 上游许可证副本
├── export_v7_seg.py  # YOLOv5 v7.0 分割 ONNX 导出脚本
├── compile_v7_seg.py  # YOLOv5 v7.0 分割 PTQ 编译封装
├── prepare_native.py  # 原生检测转换辅助脚本
├── prepare_s.py  # S 系列检测转换辅助脚本
├── converted_targets_20261103.json  # 已转换检测元数据
├── recipes/  # S 系列转换配方
├── tests/  # 主机单元测试
├── yolov5_detect_bayese_640x640_nchw.yaml  # X5 NCHW 配置
└── yolov5_detect_bayese_640x640_nv12.yaml  # X5 NV12 配置
```

<a id="toolchain-targets"></a>

## 工具链与目标

转换在 x86 Linux 主机的 OE X5 环境内执行（`hb_mapper`、`hb_perf`、`hrt_model_exec` 由该环境提供）；板卡不是转换主机。

两个随仓 YAML 是 X5 Bayes-e 640x640 配置，保留 `O3`、latency 模式、default calibration 和 `scale_value: 0.003921568627451`。未包含 S100/S600 Nash-e 或 S100P Nash-m 的转换 YAML。不能把 X5 YAML 套到 S HBM。

<a id="export"></a>

## 导出

在上游仓库的外部 clone 中操作，不在本示例目录内。

### YOLOv5 tag v2.0

克隆官方仓库、切换到 `v2.0`，并下载匹配的预训练权重：

```bash
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
git checkout v2.0
git branch

wget https://github.com/ultralytics/yolov5/releases/download/v2.0/yolov5s.pt -O yolov5s_tag2.0.pt
python3 -m pip install -r requirements.txt
```

修改 `models/yolo.py`，使检测头输出 NHWC：

```python
def forward(self, x):
    return [self.m[i](x[i]).permute(0, 2, 3, 1).contiguous() for i in range(self.nl)]
```

把 `models/export.py` 复制到仓库根目录并更新默认导出参数：

```bash
cp models/export.py export.py
```

```python
parser.add_argument('--weights', type=str, default='./yolov5s_tag2.0.pt', help='weights path')
parser.add_argument('--img-size', nargs='+', type=int, default=[640, 640], help='image size')
parser.add_argument('--batch-size', type=int, default=1, help='batch size')
```

改写 ONNX 导出块，使模型以 `opset_version=11` 导出、输出名为 `small / medium / big`、可选 `onnxsim` 简化；然后执行：

完整导出与简化代码：

```python
# ONNX export
try:
    import onnx
    from onnxsim import simplify

    print('\nStarting ONNX export with onnx %s...' % onnx.__version__)
    f = opt.weights.replace('.pt', '.onnx')  # filename
    model.fuse()  # only for ONNX
    torch.onnx.export(model, img, f, verbose=False, opset_version=11, input_names=['images'],
                      output_names=['small', 'medium', 'big'])
    # Checks
    onnx_model = onnx.load(f)  # load onnx model
    onnx.checker.check_model(onnx_model)  # check onnx model
    print(onnx.helper.printable_graph(onnx_model.graph))  # print a human readable model
    # simplify
    onnx_model, check = simplify(
        onnx_model,
        dynamic_input_shape=False,
        input_shapes=None)
    assert check, 'assert check failed'
    onnx.save(onnx_model, f)
    print('ONNX export success, saved as %s' % f)
except Exception as e:
    print('ONNX export failure: %s' % e)
```

```bash
python3 export.py
```

### YOLOv5 tag v7.0

克隆、切换到 `v7.0` 并下载权重：

```bash
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
git checkout v7.0
git branch

wget https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.pt
```

`models/yolo.py` 保持同样的 NHWC 检测头修改。更新 `export.py`，使其仅导出 ONNX、`opset=11`、输出名为 `small / medium / big`：

```python
parser.add_argument('--weights', nargs='+', type=str, default=ROOT / 'yolov5s_tag6.2.pt', help='model.pt path(s)')
parser.add_argument('--imgsz', '--img', '--img-size', nargs='+', type=int, default=[640, 640], help='image (h, w)')
parser.add_argument('--simplify', default=True, action='store_true', help='ONNX: simplify model')
parser.add_argument('--opset', type=int, default=11, help='ONNX: opset version')
parser.add_argument('--include', nargs='+', default=['onnx'], help='torchscript, onnx, openvino, engine, coreml, saved_model, pb, tflite, edgetpu, tfjs')
```

将 `export_onnx` 中的调用替换为：

```python
torch.onnx.export(
    model.cpu() if dynamic else model,  # --dynamic only compatible with cpu
    im.cpu() if dynamic else im,
    f,
    verbose=False,
    opset_version=opset,
    do_constant_folding=True,
    input_names=['images'],
    output_names=['small', 'medium', 'big'],
    dynamic_axes=dynamic or None)
```

然后执行 `python3 export.py --weights yolov5n.pt`。

<a id="calibration"></a>

## 校准

YAML 指向 `./calibration_data_rgb_f32_coco_640`，声明 `cal_data_type: float32`、`calibration_type: default`。未随附校准数据生成器；该目录与代表性 COCO 张量是外部前置，不能把随附推理图当校准集。

<a id="compile"></a>

## 编译

在 `samples/vision/yolov5/conversion` 中，把匹配的外部 ONNX 和校准目录放到所选 YAML 指定路径后：

```bash
# v2.0
hb_mapper checker --model-type onnx --march bayes-e --model yolov5s_tag_v2.0_detect.onnx
hb_mapper makertbin --model-type onnx --config yolov5_detect_bayese_640x640_nv12.yaml

# v7.0
hb_mapper checker --model-type onnx --march bayes-e --model yolov5n_tag_v7.0_detect.onnx
hb_mapper makertbin --model-type onnx --config yolov5_detect_bayese_640x640_nv12.yaml
```

预期产物是 YAML 工作目录下按前缀命名的文件，例如 `yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin`。NCHW YAML 作为源参考保留；其运行时输入声明是 NCHW，而发布的 X5 运行时路径是 NV12，应选择与运行时输入匹配的配置。

<a id="validation"></a>

## 转换后验证

在 OE 主机/板端环境可视化编译产物并检查输入输出：

```bash
hb_perf yolov5s_tag_v2.0_detect_640x640_bayese_nv12.bin
hrt_model_exec model_info --model_file yolov5s_tag_v2.0_detect_640x640_bayese_nv12.bin
```

成功条件是三个 `(1,H/stride,W/stride,255)` head、640 输入元数据与所选目标路径的输出行为一致。`model/README_cn.md` 中的使用[推理指南](../runtime/python/README_cn.md)中的匹配命令检查编译模型。

<a id="artifacts"></a>

## 产物

`yolov5_detect_bayese_640x640_nchw.yaml` 和 `yolov5_detect_bayese_640x640_nv12.yaml` 分别定义 X5 NCHW 与 NV12 转换配置。发布运行时制品见 `model/README_cn.md`。


### 模型信息与 Mapper 报告示例

以下报告对应 X5 v2.0/v7.0 NV12 转换。模型加载耗时和逐节点余弦相似度属于所列模型与工具链报告；应用耗时或数据集精度通过推理及评估命令获取。

```bash
[BPU_PLAT]BPU Platform Version(1.3.6)!
[HBRT] set log level as 0. version = 3.15.54.0
[DNN] Runtime version = 1.23.10_(3.15.54 HBRT)
[A][DNN][packed_model.cpp:247][Model](2024-09-11,20:21:38.941.75) [HorizonRT] The model builder version = 1.23.8
Load model to DDR cost 249.627ms.
This model file has 1 model:
[yolov5s_tag_v2.0_detect_640x640_bayese_nv12]
---------------------------------------------------------------------
[model name]: yolov5s_tag_v2.0_detect_640x640_bayese_nv12

input[0]:
name: images
input source: HB_DNN_INPUT_FROM_PYRAMID
valid shape: (1,3,640,640,)
aligned shape: (1,3,640,640,)
aligned byte size: 614400
tensor type: HB_DNN_IMG_TYPE_NV12
tensor layout: HB_DNN_LAYOUT_NCHW
quanti type: NONE
stride: (0,0,0,0,)

output[0]:
name: small
valid shape: (1,80,80,255,)
aligned shape: (1,80,80,255,)
aligned byte size: 6528000
tensor type: HB_DNN_TENSOR_TYPE_F32
tensor layout: HB_DNN_LAYOUT_NHWC
quanti type: NONE
stride: (6528000,81600,1020,4,)

output[1]:
name: medium
valid shape: (1,40,40,255,)
aligned shape: (1,40,40,255,)
aligned byte size: 1632000
tensor type: HB_DNN_TENSOR_TYPE_F32
tensor layout: HB_DNN_LAYOUT_NHWC
quanti type: NONE
stride: (1632000,40800,1020,4,)

output[2]:
name: big
valid shape: (1,20,20,255,)
aligned shape: (1,20,20,255,)
aligned byte size: 408000
tensor type: HB_DNN_TENSOR_TYPE_F32
tensor layout: HB_DNN_LAYOUT_NHWC
quanti type: NONE
stride: (408000,20400,1020,4,)
```

```bash
[BPU_PLAT]BPU Platform Version(1.3.6)!
[HBRT] set log level as 0. version = 3.15.54.0
[DNN] Runtime version = 1.23.10_(3.15.54 HBRT)
[A][DNN][packed_model.cpp:247][Model](2024-09-11,20:09:38.351.997) [HorizonRT] The model builder version = 1.23.8
Load model to DDR cost 141.097ms.
This model file has 1 model:
[yolov5n_tag_v7.0_detect_640x640_bayese_nv12]
---------------------------------------------------------------------
[model name]: yolov5n_tag_v7.0_detect_640x640_bayese_nv12

input[0]:
name: images
input source: HB_DNN_INPUT_FROM_PYRAMID
valid shape: (1,3,640,640,)
aligned shape: (1,3,640,640,)
aligned byte size: 614400
tensor type: HB_DNN_IMG_TYPE_NV12
tensor layout: HB_DNN_LAYOUT_NCHW
quanti type: NONE
stride: (0,0,0,0,)

output[0]:
name: small
valid shape: (1,80,80,255,)
aligned shape: (1,80,80,255,)
aligned byte size: 6528000
tensor type: HB_DNN_TENSOR_TYPE_F32
tensor layout: HB_DNN_LAYOUT_NHWC
quanti type: NONE
stride: (6528000,81600,1020,4,)

output[1]:
name: medium
valid shape: (1,40,40,255,)
aligned shape: (1,40,40,255,)
aligned byte size: 1632000
tensor type: HB_DNN_TENSOR_TYPE_F32
tensor layout: HB_DNN_LAYOUT_NHWC
quanti type: NONE
stride: (1632000,40800,1020,4,)

output[2]:
name: big
valid shape: (1,20,20,255,)
aligned shape: (1,20,20,255,)
aligned byte size: 408000
tensor type: HB_DNN_TENSOR_TYPE_F32
tensor layout: HB_DNN_LAYOUT_NHWC
quanti type: NONE
stride: (408000,20400,1020,4,)
```

```bash
ONNX IR version:          6
Opset version:            ['ai.onnx v11', 'horizon v1']
Producer:                 pytorch v2.1.1
Domain:                   None
Model version:            None
Graph input:
    images:               shape=[1, 3, 640, 640], dtype=FLOAT32
Graph output:
    small:                shape=[1, 80, 80, 255], dtype=FLOAT32
    medium:               shape=[1, 40, 40, 255], dtype=FLOAT32
    big:                  shape=[1, 20, 20, 255], dtype=FLOAT32
2024-09-11 15:44:40,195 file: build.py func: build line No: 39 End to prepare the onnx model.
2024-09-11 15:44:40,450 file: build.py func: build line No: 197 Saving model: yolov5n_tag_v7.0_detect_640x640_bayese_nv12_original_float_model.onnx.
2024-09-11 15:44:40,450 file: build.py func: build line No: 36 Start to optimize the model.
2024-09-11 15:44:40,800 file: build.py func: build line No: 39 End to optimize the model.
2024-09-11 15:44:40,806 file: build.py func: build line No: 197 Saving model: yolov5n_tag_v7.0_detect_640x640_bayese_nv12_optimized_float_model.onnx.
2024-09-11 15:44:40,806 file: build.py func: build line No: 36 Start to calibrate the model.
2024-09-11 15:44:41,009 file: calibration_data_set.py func: calibration_data_set line No: 82 input name: images,  number_of_samples: 50
2024-09-11 15:44:41,009 file: calibration_data_set.py func: calibration_data_set line No: 93 There are 50 samples in the calibration data set.
2024-09-11 15:44:41,012 file: default_calibrater.py func: default_calibrater line No: 122 Run calibration model with default calibration method.
2024-09-11 15:44:42,100 file: calibrater.py func: calibrater line No: 235 Calibration using batch 8
2024-09-11 15:44:46,659 file: ort.py func: ort line No: 179 Reset batch_size=1 and execute forward again...
2024-09-11 15:47:07,752 file: default_calibrater.py func: default_calibrater line No: 140 Select max-percentile:percentile=0.99995 method.
2024-09-11 15:47:10,778 file: build.py func: build line No: 39 End to calibrate the model.
2024-09-11 15:47:10,800 file: build.py func: build line No: 197 Saving model: yolov5n_tag_v7.0_detect_640x640_bayese_nv12_calibrated_model.onnx.
2024-09-11 15:47:10,801 file: build.py func: build line No: 36 Start to quantize the model.
2024-09-11 15:47:12,347 file: build.py func: build line No: 39 End to quantize the model.
2024-09-11 15:47:12,408 file: build.py func: build line No: 197 Saving model: yolov5n_tag_v7.0_detect_640x640_bayese_nv12_quantized_model.onnx.
2024-09-11 15:47:12,732 file: build.py func: build line No: 36 Start to compile the model with march bayes-e.
2024-09-11 15:47:12,867 file: hybrid_build.py func: hybrid_build line No: 133 Compile submodel: main_graph_subgraph_0
2024-09-11 15:47:13,097 file: hbdk_cc.py func: hbdk_cc line No: 115 hbdk-cc parameters:['--O3', '--core-num', '1', '--fast', '--input-layout', 'NHWC', '--output-layout', 'NHWC', '--input-source', 'pyramid']
2024-09-11 15:47:13,097 file: hbdk_cc.py func: hbdk_cc line No: 116 hbdk-cc command used:hbdk-cc -f hbir -m /tmp/tmp_prdnrjp/main_graph_subgraph_0.hbir -o /tmp/tmp_prdnrjp/main_graph_subgraph_0.hbm --march bayes-e --progressbar --O3 --core-num 1 --fast --input-layout NHWC --output-layout NHWC --input-source pyramid
2024-09-11 15:49:27,117 file: tool_utils.py func: tool_utils line No: 326 consumed time 133.975
2024-09-11 15:49:27,211 file: tool_utils.py func: tool_utils line No: 326 FPS=288.9, latency = 3461.4 us, DDR = 16197440 bytes   (see main_graph_subgraph_0.html)
2024-09-11 15:49:27,273 file: build.py func: build line No: 39 End to compile the model with march bayes-e.
2024-09-11 15:49:27,408 file: print_node_info.py func: print_node_info line No: 57 The converted model node information:
================================================================================================================================
Node                                                ON   Subgraph  Type          Cosine Similarity  Threshold   In/Out DataType
---------------------------------------------------------------------------------------------------------------------------------
HZ_PREPROCESS_FOR_images                            BPU  id(0)     HzPreprocess  0.999967           127.000000  int8/int8
/model.0/conv/Conv                                  BPU  id(0)     Conv          0.999724           1.127231    int8/int8
/model.0/act/Mul                                    BPU  id(0)     HzSwish       0.999239           22.935776   int8/int8
/model.1/conv/Conv                                  BPU  id(0)     Conv          0.996699           20.392370   int8/int8
/model.1/act/Mul                                    BPU  id(0)     HzSwish       0.995564           69.509407   int8/int8
/model.2/cv1/conv/Conv                              BPU  id(0)     Conv          0.996266           61.730789   int8/int8
/model.2/cv1/act/Mul                                BPU  id(0)     HzSwish       0.996379           32.784687   int8/int8
/model.2/m/m.0/cv1/conv/Conv                        BPU  id(0)     Conv          0.987249           14.013276   int8/int8
/model.2/m/m.0/cv1/act/Mul                          BPU  id(0)     HzSwish       0.987381           24.406996   int8/int8
/model.2/m/m.0/cv2/conv/Conv                        BPU  id(0)     Conv          0.983127           10.855639   int8/int8
/model.2/m/m.0/cv2/act/Mul                          BPU  id(0)     HzSwish       0.987979           15.401920   int8/int8
UNIT_CONV_FOR_/model.2/m/m.0/Add                    BPU  id(0)     Conv          0.996379           14.013276   int8/int8
/model.2/cv2/conv/Conv                              BPU  id(0)     Conv          0.992321           61.730789   int8/int8
/model.2/cv2/act/Mul                                BPU  id(0)     HzSwish       0.993225           62.547588   int8/int8
/model.2/Concat                                     BPU  id(0)     Concat        0.993569           17.940353   int8/int8
/model.2/cv3/conv/Conv                              BPU  id(0)     Conv          0.988253           17.940353   int8/int8
/model.2/cv3/act/Mul                                BPU  id(0)     HzSwish       0.989918           10.508739   int8/int8
/model.3/conv/Conv                                  BPU  id(0)     Conv          0.982787           7.924888    int8/int8
/model.3/act/Mul                                    BPU  id(0)     HzSwish       0.988654           8.092022    int8/int8
/model.4/cv1/conv/Conv                              BPU  id(0)     Conv          0.992336           5.621616    int8/int8
/model.4/cv1/act/Mul                                BPU  id(0)     HzSwish       0.993258           3.872177    int8/int8
/model.4/m/m.0/cv1/conv/Conv                        BPU  id(0)     Conv          0.987385           2.466782    int8/int8
/model.4/m/m.0/cv1/act/Mul                          BPU  id(0)     HzSwish       0.989359           5.410062    int8/int8
/model.4/m/m.0/cv2/conv/Conv                        BPU  id(0)     Conv          0.982610           4.081088    int8/int8
/model.4/m/m.0/cv2/act/Mul                          BPU  id(0)     HzSwish       0.989846           5.585560    int8/int8
UNIT_CONV_FOR_/model.4/m/m.0/Add                    BPU  id(0)     Conv          0.993258           2.466782    int8/int8
/model.4/m/m.1/cv1/conv/Conv                        BPU  id(0)     Conv          0.980726           4.777254    int8/int8
/model.4/m/m.1/cv1/act/Mul                          BPU  id(0)     HzSwish       0.983446           4.889826    int8/int8
/model.4/m/m.1/cv2/conv/Conv                        BPU  id(0)     Conv          0.982318           3.377826    int8/int8
/model.4/m/m.1/cv2/act/Mul                          BPU  id(0)     HzSwish       0.985909           7.605175    int8/int8
UNIT_CONV_FOR_/model.4/m/m.1/Add                    BPU  id(0)     Conv          0.992652           4.777254    int8/int8
/model.4/cv2/conv/Conv                              BPU  id(0)     Conv          0.982260           5.621616    int8/int8
/model.4/cv2/act/Mul                                BPU  id(0)     HzSwish       0.985327           7.687179    int8/int8
/model.4/Concat                                     BPU  id(0)     Concat        0.990299           7.244858    int8/int8
/model.4/cv3/conv/Conv                              BPU  id(0)     Conv          0.982896           7.244858    int8/int8
/model.4/cv3/act/Mul                                BPU  id(0)     HzSwish       0.981238           5.655891    int8/int8
/model.5/conv/Conv                                  BPU  id(0)     Conv          0.980117           3.714849    int8/int8
/model.5/act/Mul                                    BPU  id(0)     HzSwish       0.976186           6.713475    int8/int8
/model.6/cv1/conv/Conv                              BPU  id(0)     Conv          0.988606           3.879521    int8/int8
/model.6/cv1/act/Mul                                BPU  id(0)     HzSwish       0.983306           4.371953    int8/int8
/model.6/m/m.0/cv1/conv/Conv                        BPU  id(0)     Conv          0.973573           1.150585    int8/int8
/model.6/m/m.0/cv1/act/Mul                          BPU  id(0)     HzSwish       0.964966           5.939588    int8/int8
/model.6/m/m.0/cv2/conv/Conv                        BPU  id(0)     Conv          0.964386           5.097388    int8/int8
/model.6/m/m.0/cv2/act/Mul                          BPU  id(0)     HzSwish       0.941962           3.874449    int8/int8
UNIT_CONV_FOR_/model.6/m/m.0/Add                    BPU  id(0)     Conv          0.983306           1.150585    int8/int8
/model.6/m/m.1/cv1/conv/Conv                        BPU  id(0)     Conv          0.948590           2.688997    int8/int8
/model.6/m/m.1/cv1/act/Mul                          BPU  id(0)     HzSwish       0.941272           5.648884    int8/int8
/model.6/m/m.1/cv2/conv/Conv                        BPU  id(0)     Conv          0.944876           4.614841    int8/int8
/model.6/m/m.1/cv2/act/Mul                          BPU  id(0)     HzSwish       0.943065           5.309185    int8/int8
UNIT_CONV_FOR_/model.6/m/m.1/Add                    BPU  id(0)     Conv          0.963641           2.688997    int8/int8
/model.6/m/m.2/cv1/conv/Conv                        BPU  id(0)     Conv          0.950161           5.153328    int8/int8
/model.6/m/m.2/cv1/act/Mul                          BPU  id(0)     HzSwish       0.941146           5.703106    int8/int8
/model.6/m/m.2/cv2/conv/Conv                        BPU  id(0)     Conv          0.933608           4.234711    int8/int8
/model.6/m/m.2/cv2/act/Mul                          BPU  id(0)     HzSwish       0.939521           6.980769    int8/int8
UNIT_CONV_FOR_/model.6/m/m.2/Add                    BPU  id(0)     Conv          0.942982           5.153328    int8/int8
/model.6/cv2/conv/Conv                              BPU  id(0)     Conv          0.964446           3.879521    int8/int8
/model.6/cv2/act/Mul                                BPU  id(0)     HzSwish       0.967606           6.328825    int8/int8
/model.6/Concat                                     BPU  id(0)     Concat        0.956309           6.556569    int8/int8
/model.6/cv3/conv/Conv                              BPU  id(0)     Conv          0.973727           6.556569    int8/int8
/model.6/cv3/act/Mul                                BPU  id(0)     HzSwish       0.957020           5.989245    int8/int8
/model.7/conv/Conv                                  BPU  id(0)     Conv          0.948621           4.072040    int8/int8
/model.7/act/Mul                                    BPU  id(0)     HzSwish       0.904375           6.163434    int8/int8
/model.8/cv1/conv/Conv                              BPU  id(0)     Conv          0.981177           4.374038    int8/int8
/model.8/cv1/act/Mul                                BPU  id(0)     HzSwish       0.973906           4.674935    int8/int8
/model.8/m/m.0/cv1/conv/Conv                        BPU  id(0)     Conv          0.896303           1.916546    int8/int8
/model.8/m/m.0/cv1/act/Mul                          BPU  id(0)     HzSwish       0.869613           8.486115    int8/int8
/model.8/m/m.0/cv2/conv/Conv                        BPU  id(0)     Conv          0.839805           8.420576    int8/int8
/model.8/m/m.0/cv2/act/Mul                          BPU  id(0)     HzSwish       0.865418           8.457147    int8/int8
UNIT_CONV_FOR_/model.8/m/m.0/Add                    BPU  id(0)     Conv          0.973906           1.916546    int8/int8
/model.8/cv2/conv/Conv                              BPU  id(0)     Conv          0.911671           4.374038    int8/int8
/model.8/cv2/act/Mul                                BPU  id(0)     HzSwish       0.893293           7.450050    int8/int8
/model.8/Concat                                     BPU  id(0)     Concat        0.866763           6.790506    int8/int8
/model.8/cv3/conv/Conv                              BPU  id(0)     Conv          0.834800           6.790506    int8/int8
/model.8/cv3/act/Mul                                BPU  id(0)     HzSwish       0.760843           7.942293    int8/int8
/model.9/cv1/conv/Conv                              BPU  id(0)     Conv          0.927259           4.785241    int8/int8
/model.9/cv1/act/Mul                                BPU  id(0)     HzSwish       0.932425           5.132613    int8/int8
/model.9/m/MaxPool                                  BPU  id(0)     MaxPool       0.979879           6.074298    int8/int8
/model.9/m_1/MaxPool                                BPU  id(0)     MaxPool       0.993464           6.074298    int8/int8
/model.9/m_2/MaxPool                                BPU  id(0)     MaxPool       0.995697           6.074298    int8/int8
/model.9/Concat                                     BPU  id(0)     Concat        0.985728           6.074298    int8/int8
/model.9/cv2/conv/Conv                              BPU  id(0)     Conv          0.931007           6.074298    int8/int8
/model.9/cv2/act/Mul                                BPU  id(0)     HzSwish       0.844819           6.023237    int8/int8
/model.10/conv/Conv                                 BPU  id(0)     Conv          0.841115           5.126980    int8/int8
/model.10/act/Mul                                   BPU  id(0)     HzSwish       0.858535           6.567430    int8/int8
/model.11/Resize                                    BPU  id(0)     Resize        0.858531           5.970518    int8/int8
/model.11/Resize_output_0_calibrated_Requantize     BPU  id(0)     HzRequantize                                 int8/int8
...el.6/cv3/act/Mul_output_0_calibrated_Requantize  BPU  id(0)     HzRequantize                                 int8/int8
/model.12/Concat                                    BPU  id(0)     Concat        0.902319           5.970518    int8/int8
/model.13/cv1/conv/Conv                             BPU  id(0)     Conv          0.947352           5.094691    int8/int8
/model.13/cv1/act/Mul                               BPU  id(0)     HzSwish       0.943633           5.366014    int8/int8
/model.13/m/m.0/cv1/conv/Conv                       BPU  id(0)     Conv          0.936760           2.916995    int8/int8
/model.13/m/m.0/cv1/act/Mul                         BPU  id(0)     HzSwish       0.949624           5.177988    int8/int8
/model.13/m/m.0/cv2/conv/Conv                       BPU  id(0)     Conv          0.935308           3.382976    int8/int8
/model.13/m/m.0/cv2/act/Mul                         BPU  id(0)     HzSwish       0.944433           5.233689    int8/int8
/model.13/cv2/conv/Conv                             BPU  id(0)     Conv          0.931966           5.094691    int8/int8
/model.13/cv2/act/Mul                               BPU  id(0)     HzSwish       0.944159           4.878307    int8/int8
/model.13/Concat                                    BPU  id(0)     Concat        0.944225           3.718071    int8/int8
/model.13/cv3/conv/Conv                             BPU  id(0)     Conv          0.941572           3.718071    int8/int8
/model.13/cv3/act/Mul                               BPU  id(0)     HzSwish       0.918719           6.580989    int8/int8
/model.14/conv/Conv                                 BPU  id(0)     Conv          0.957411           3.749895    int8/int8
/model.14/act/Mul                                   BPU  id(0)     HzSwish       0.957810           4.743949    int8/int8
/model.15/Resize                                    BPU  id(0)     Resize        0.957814           4.288212    int8/int8
/model.15/Resize_output_0_calibrated_Requantize     BPU  id(0)     HzRequantize                                 int8/int8
...el.4/cv3/act/Mul_output_0_calibrated_Requantize  BPU  id(0)     HzRequantize                                 int8/int8
/model.16/Concat                                    BPU  id(0)     Concat        0.962476           4.288212    int8/int8
/model.17/cv1/conv/Conv                             BPU  id(0)     Conv          0.974061           4.112339    int8/int8
/model.17/cv1/act/Mul                               BPU  id(0)     HzSwish       0.983879           4.123950    int8/int8
/model.17/m/m.0/cv1/conv/Conv                       BPU  id(0)     Conv          0.980654           2.366742    int8/int8
/model.17/m/m.0/cv1/act/Mul                         BPU  id(0)     HzSwish       0.982723           3.656986    int8/int8
/model.17/m/m.0/cv2/conv/Conv                       BPU  id(0)     Conv          0.964849           2.821121    int8/int8
/model.17/m/m.0/cv2/act/Mul                         BPU  id(0)     HzSwish       0.959107           7.418919    int8/int8
/model.17/cv2/conv/Conv                             BPU  id(0)     Conv          0.961160           4.112339    int8/int8
/model.17/cv2/act/Mul                               BPU  id(0)     HzSwish       0.947822           8.756002    int8/int8
/model.17/Concat                                    BPU  id(0)     Concat        0.951943           4.927598    int8/int8
/model.17/cv3/conv/Conv                             BPU  id(0)     Conv          0.924104           4.927598    int8/int8
/model.17/cv3/act/Mul                               BPU  id(0)     HzSwish       0.948889           20.271854   int8/int8
/model.18/conv/Conv                                 BPU  id(0)     Conv          0.932838           20.202873   int8/int8
/model.18/act/Mul                                   BPU  id(0)     HzSwish       0.929389           5.688267    int8/int8
/model.19/Concat                                    BPU  id(0)     Concat        0.949843           4.288212    int8/int8
/model.20/cv1/conv/Conv                             BPU  id(0)     Conv          0.908277           4.288212    int8/int8
/model.20/cv1/act/Mul                               BPU  id(0)     HzSwish       0.917393           4.524426    int8/int8
/model.20/m/m.0/cv1/conv/Conv                       BPU  id(0)     Conv          0.943680           3.775438    int8/int8
/model.20/m/m.0/cv1/act/Mul                         BPU  id(0)     HzSwish       0.932270           4.696353    int8/int8
/model.20/m/m.0/cv2/conv/Conv                       BPU  id(0)     Conv          0.931095           2.750212    int8/int8
/model.20/m/m.0/cv2/act/Mul                         BPU  id(0)     HzSwish       0.941526           8.871795    int8/int8
/model.20/cv2/conv/Conv                             BPU  id(0)     Conv          0.914818           4.288212    int8/int8
/model.20/cv2/act/Mul                               BPU  id(0)     HzSwish       0.897235           5.465163    int8/int8
/model.20/Concat                                    BPU  id(0)     Concat        0.923493           4.722447    int8/int8
/model.20/cv3/conv/Conv                             BPU  id(0)     Conv          0.924307           4.722447    int8/int8
/model.20/cv3/act/Mul                               BPU  id(0)     HzSwish       0.931528           21.215944   int8/int8
/model.21/conv/Conv                                 BPU  id(0)     Conv          0.892469           21.054279   int8/int8
/model.21/act/Mul                                   BPU  id(0)     HzSwish       0.886928           7.410546    int8/int8
/model.22/Concat                                    BPU  id(0)     Concat        0.871830           5.970518    int8/int8
/model.23/cv1/conv/Conv                             BPU  id(0)     Conv          0.855442           5.970518    int8/int8
/model.23/cv1/act/Mul                               BPU  id(0)     HzSwish       0.805934           7.578112    int8/int8
/model.23/m/m.0/cv1/conv/Conv                       BPU  id(0)     Conv          0.879370           5.911558    int8/int8
/model.23/m/m.0/cv1/act/Mul                         BPU  id(0)     HzSwish       0.848773           7.282393    int8/int8
/model.23/m/m.0/cv2/conv/Conv                       BPU  id(0)     Conv          0.904308           4.925912    int8/int8
/model.23/m/m.0/cv2/act/Mul                         BPU  id(0)     HzSwish       0.890898           11.411656   int8/int8
/model.23/cv2/conv/Conv                             BPU  id(0)     Conv          0.894634           5.970518    int8/int8
/model.23/cv2/act/Mul                               BPU  id(0)     HzSwish       0.867974           7.260511    int8/int8
/model.23/Concat                                    BPU  id(0)     Concat        0.878335           6.109259    int8/int8
/model.23/cv3/conv/Conv                             BPU  id(0)     Conv          0.907323           6.109259    int8/int8
/model.23/cv3/act/Mul                               BPU  id(0)     HzSwish       0.920191           19.757231   int8/int8
/model.24/m.0/Conv                                  BPU  id(0)     Conv          0.996857           20.202873   int8/int32
/model.24/m.1/Conv                                  BPU  id(0)     Conv          0.997903           21.054279   int8/int32
/model.24/m.2/Conv                                  BPU  id(0)     Conv          0.998209           19.711018   int8/int32
```

<a id="known-gaps"></a>

## 缺失项

- 没有锁定上游 commit、权重文件、exporter、校准生成器或 S 转换配方。
- X5 Python 与 S 的物理张量协议、NMS 和反量化不同，不能用一段共享转换说明替代 target-specific 元数据。
- 清单发布 SHA-256 未知。

<!-- converted-all-20261103 -->

## 本轮 S 系列转换规格（2026-11-03）

每个目标使用自己的 PTQ、BC、完整 NodeInfo 和最终 OE。内部 INT16 配置不能替代实际公共 dtype；本轮按已读取的 float32 输出绑定。具体配方及 SHA 见 [converted_targets_20261103.json](converted_targets_20261103.json)。

- `s100p / n-v7.0-native-20261102-s100p-o1-20261103 / model`: [n_v7.0_native_20261102_s100p_o1_20261103_s100p_model.yaml](recipes/n_v7.0_native_20261102_s100p_o1_20261103_s100p_model.yaml)
- `s100p / s-v2.0-native-20261102-s100p-o1-20261103 / model`: [s_v2.0_native_20261102_s100p_o1_20261103_s100p_model.yaml](recipes/s_v2.0_native_20261102_s100p_o1_20261103_s100p_model.yaml)

原始浮点门禁的阈值、真实输入和 checkpoint 绑定保持不变。编译估算及首条校准输入的 NodeInfo 诊断不作为数据集精度或板端性能。

<a id="segment-v7"></a>
### YOLOv5 v7.0 实例分割

从官方 [v7.0 release](https://github.com/ultralytics/yolov5/releases/tag/v7.0) 下载对应的 `yolov5{n,s,m,l,x}-seg.pt`，并使用提交 `915bbf294bb74c859f0b41f1c23bc395014ea679` 的干净源码。在安装上游依赖、PyTorch、ONNX 和 ONNX Runtime 的独立进程中执行。脚本在反序列化前核对权重摘要，使用实图和固定种子的输入比对四路原始输出，原子写入 `model.onnx` 和 `manifest.json`。

从仓库根目录导出指定尺寸（将 n 改为 s、m、l 或 x）：

```bash
python3 -m samples.vision.yolov5.conversion.export_v7_seg --source ../yolov5 \
  --weights yolov5n-seg.pt --image test.jpg --opset 11 --output seg-n
```

X5 使用 opset 11，S 系列新导出使用 17。此前四板配方均使用 opset 11，复现旧图时选择 11；新导出的 opset 17 需独立验证精度。

ONNX 输入为 RGB float32 NCHW 640×640 除以 255。等比缩放时对尺寸四舍五入、线性插值并居中填充 114。四路输出均为 float32 NHWC，分别是 `pred_8`、`pred_16`、`pred_32`（每点 351 通道）和 `proto`（160×160×32）。

在 X5 OE 1.2.8-py310 或 S OpenExplorer 3.7.0 容器中运行：

```bash
python3 -m samples.vision.yolov5.conversion.compile_v7_seg --platform x5 \
  --onnx seg-n/model.onnx --manifest seg-n/manifest.json \
  --cal-images "$CAL_IMAGES" --val-images "$COCO_ROOT/val2017" \
  --output seg-n-x5
```

每个目标使用独立输出目录，将 `x5` 替换为 `s100`、`s100p` 或 `s600`。编译前核对 5000 张验证图片与校准训练图片的文件名及 SHA-256，确保无交集。X5 编译入口根据权重 SHA-256 为 YOLOv5n-Seg 和 YOLOv5x-Seg 选择最大值校准（`calibration_type: max`、`max_percentile: 1.0`）。其余变体及平台使用自动校准。各配方均使用全部校准图片、2 个编译任务和 latency 模式，工具链参数见下表。

| 目标 | March | 编译器 | 优化级别 |
|---|---|---|---|
| x5 | bayes-e | hb_mapper makertbin | O3 |
| s100 | nash-e | hb_compile | O2 |
| s100p | nash-m | hb_compile | O2 |
| s600 | nash-p | hb_compile | O2 |

生成的配置与中间文件保留在输出工作区。脚本写入包含制品文件名和 SHA-256 的 `conversion-manifest.json`，按[模型准备指南](../model/README_cn.md#segment-preparation)将独立制品复制至相应路径。X5 校准为 RGB float32 0–255 NCHW 裸数据，scale 为 1/255；S 使用归一化 RGB float32 NCHW NPY。编译制品必须有四路 float32 NHWC 输出。使用 `hrt_model_exec model_info --model_file FILE.bin`（X5）或 `hb_model_info FILE.hbm`（S）检查单模型、四路输出及输入；X5 为打包 NV12，S 为独立 Y/UV 平面。使用[评估脚本](../evaluator/README_cn.md#command)验证框 AP 和掩码 AP。
