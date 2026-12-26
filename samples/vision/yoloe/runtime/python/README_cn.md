[English](README.md) | 简体中文

# YOLOE Python 运行时

普通推理加 `--no-save` 可跳过结果文件。X5 本地 v8s/m/l 和 26 系列使用全范围 NV12，历史 11s/m/l 沿用 I420 转换。S 系列保持分离的 Y 和 UV 输入。

新转换的 X5 制品通过 `--target x5 --variant 11s-native-20261102` 显式选择，保留完整十个 FLOAT32 输出头，并使用该制品专用的 full-range NV12 输入转换。精确身份见[模型说明](../../model/README_cn.md#converted-x5-11s-2026-11-02)。旧默认选项和历史实测保持不变；该制品尚无板端精度或性能测量。

<a id="overview"></a>
## Python 推理

运行 YOLOE-11/26 无提示检测与实例分割。`YOLOE` 初始化所选模型的 Runtime，通过 `predict` 返回检测框、分数、类别 ID 与掩码。

<a id="directory"></a>
## 目录结构

```text
python/
├── cli.py  # 发布选择、配置、参数与结果渲染
├── main.py  # 命令行入口：构造模型并调用 predict
├── run.sh  # 定位 Python 入口并转发参数
└── yoloe.py  # 模型阶段、张量绑定、Runner 与预测
```

<a id="environment"></a>
## 环境

Python 3.10+，NumPy/OpenCV/SciPy/PyYAML；只有实际模型执行才导入板端 `hbm_runtime`。系统环境要求见 [主说明](../../README_cn.md#prerequisites)。S100 YOLOE-11s 与 S100/S100P YOLOE-26 n/s/m/l/x 可直接运行发布模型的原生 SCALE 量化输出。

<a id="usage"></a>
## 使用

```bash
# cwd: repository root
bash samples/vision/yoloe/model/download.sh --target x5 --variant 11s
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11s
```

缺省无参数运行会检测当前板卡，推导默认变体；推理前需下载对应的发布模型。自定义 X5 命令如下：

```bash
# cwd: repository root; first prepare 11m using model/download.sh --target x5 --variant 11m
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m --score-thres 0.35 --resize-type 0
```

成功为 rc=0，JSON 含检测数/类别/分数/结果图路径；rc=2 表示错误。dry-run 只确认选择与契约，SDK 兼容性以实际加载为准。

<a id="parameters"></a>
## 参数

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `auto` | 执行目标；auto 读取本地身份 |
| `--variant` | str | `null` | v8s/m/l、11s/m/l 或 26n/s/m/l/x；按目标推导缺省 |
| `--asset-id` | str | `null` | 精确源发布 ID |
| `--model-path` | str | `null` | 原发布文件或另行转换浮点文件 |
| `--local-float-sha256` | str | `null` | 本地浮点转换文件哈希；必须配合路径 |
| `--test-img` | str | `samples/vision/yoloe/test_data/office_desk.jpg` | 输入 BGR 图片 |
| `--label-file` | str | `samples/vision/yoloe/test_data/classes.names` | 哈希固定的 4585 类词表 |
| `--no-save` | flag | `false` | 默认保存，指定此参数关闭保存 |
| `--img-save-path` | str | `samples/vision/yoloe/test_data/result.jpg` | 叠加框与掩码的输出图片 |
| `--score-thres` | float | `0.25` | 严格大于此 sigmoid 概率 |
| `--nms-thres` | float | `null` | 11 缺省 0.7；26 禁止设置 |
| `--resize-type` | int | `1` | 11：0 拉伸/1 letterbox；26 只允许 1 |
| `--no-morph` | flag | `false` | 关闭 S11 命令行默认的形态学开运算 |
| `--no-contour` | flag | `false` | 关闭掩码轮廓线 |
| `--max-det` | int | `300` | 26 的最大候选数 1..8400；11/v8 在 NMS 后最多保留 300 个框 |
| `--multi-label` | flag | `false` | 仅 26，允许同一 anchor 多类别 |
| `--priority` | int | `0` | 调度优先级 0..255 |
| `--bpu-cores` | int | `[0]` | 非负 BPU 核编号；合法板端范围由 SDK 判断 |
| `--list-models` | flag | `false` | 列出发布矩阵，不加载 SDK |
| `--dry-run` | flag | `false` | 解析并输出选择，不加载模型；须显式目标板卡 |

X5 11 先将置信阈值夹紧至 `[1e-6,1-1e-6]`，再转为 logit；S11/26 直接使用给定阈值。

<a id="results"></a>
## 结果

`Result.boxes` 为 float32 `[N,4]` 原图连续 xyxy 像素坐标，裁剪到 `[0,W]/[0,H]`；`scores` 是 `[N]` float32 sigmoid 概率；`class_ids` 是 `[N]` int64 固定词表 ID，不能直接用作 COCO 类别 ID。X5 DFL 裁剪概率图后返回全图 bool `[N,H,W]` 掩码（`mask_layout="full"`）。S11 和 E26 按检测框返回 ROI（`mask_layout="roi"`）。S11 将框坐标截断为整数，退化 ROI 的宽或高可为零，输出严格为二值 `uint8 {0, 1}`。E26 输出 bool。结果独立拥有内存。

CLI 保存彩色叠加图（默认 `test_data/result.jpg`），并打印包含 `target`、`variant`、`count`、`class_ids`、`scores`、`mask_layout`、`image_saved`（所保存叠加图的路径）七个键的 JSON 报告。`Result.boxes` 属于 Python `predict` API；CLI JSON 不含 boxes，也不单独保存掩码图文件。CLI 入口组织为：`main.py` 解析选择、构造 `Config`、构造 `YOLOE`（模型自行加载推理执行器）、调用一次 `predict` 并渲染结果；`cli.py` 负责参数、发布资产选择/列表、`--list-models`/`--dry-run` 模式、输入加载与 JSON 报告/叠加图渲染。绑定、Runner 与解码等全部模型阶段位于 `yoloe.py`。

<a id="integration-example"></a>
## 集成示例

前提：Python 3.10+ 环境，并已在 X5 上通过 `model/download.sh` 显式准备 11s 模型；板端运行会加载板端 `hbm_runtime` SDK。

```python
# cwd: repository root; on X5 after the explicit model/download.sh step
from samples.vision.yoloe.runtime.python.cli import resolve_selection, SAMPLE_DIR
from samples.vision.yoloe.runtime.python.cli import load_inputs
from samples.vision.yoloe.runtime.python.yoloe import YOLOE, Config
selection = resolve_selection("x5", variant="11s")
image, labels = load_inputs(SAMPLE_DIR / "test_data/office_desk.jpg", SAMPLE_DIR / "test_data/classes.names")
task = YOLOE(selection, Config())
result = task.predict(image)
print(result.boxes.shape, result.mask_layout)
```

配置及校验位于 `cli.py`，与原生启动器共用，不引入图片或 SDK 模块；`from...yoloe import Config` 导入方式同样支持。

<a id="stage-io"></a>
## 三阶段接口

`YOLOE(selection, Config, runner=...)` 构造任务，Config 冻结。阶段统一命名为
`preprocess` / `infer` / `postprocess`，既有 `pre_process` / `forward` / `post_process`
为别名（每阶段只有一个实现）。preprocess 接受非空 uint8 BGR HWC；返回 `Prepared.tensors` 和本次调用关联的 `context`。X5 发送一维 packed NV12，共 614400 字节；S 发送 Y `[1,640,640,1]`、UV `[1,320,320,2]`。11 使用截断尺寸/127 填充（拉伸使用最近邻），26 使用四舍五入尺寸/114 填充。

infer 只调用一次推理执行器，保留输出原生数据类型；postprocess 对整数头按已校验的 SCALE 描述符反量化，float32 头原样保留；分类头保持 raw logits，由解码器执行 sigmoid。输出是借用的 `RawOutputs`，必须在下一次 SDK 调用前消费，或由调用者复制。每 stride 8/16/32 为 cls 4585、box 64（11）或 4（26）、mces 32，另有 NHWC `[1,160,160,32]` proto。实际输出按完整形状唯一绑定，不依赖名字/枚举顺序。

S26 使用 split NV12 Y `[1,640,640,1]` 与 UV `[1,320,320,2]`；分类、box、掩码系数为 int32，proto 为 int8。S11 分类为 float32，DFL box 与掩码系数为 int32，proto 为 int16。逐通道 SCALE 按描述符声明的 axis 广播，标量 SCALE 作用于整个张量。

postprocess 必须收到匹配的上下文。E11/v8 使用 DFL 与 NMS；X5 在低分辨率裁剪掩码概率后两次线性插值，S11 在 Lanczos4 和可选开运算后将非零像素归一为 1，保留 ROI 的零尺寸轴。26 在 640 尺寸插值 logits 后二值化，去 padding 并最近邻还原，返回 bool ROI 掩码。框按实际整数缩放的横纵比例还原。每次 `predict` 自带本次图像的上下文串联三阶段；每张图调用一次。

需要中间张量时可以显式调用三个阶段；它与 `predict` 等价，同样只执行一次推理：

```python
prepared = task.preprocess(image)
raw = task.infer(prepared)
result = task.postprocess(raw, prepared.context)
```

库 `Config` 的 `do_morph` 默认 False；CLI 在 S11 运行时传入 `do_morph=True`（可用 `--no-morph` 关闭）。调度使用 `runner.set_scheduling_params`。

X5 接受两种 RGB 形状描述符 `[1,3,640,640]` 与 `[1,640,640,3]`，两者实际仍发送 614400 字节 packed NV12。共享绑定器只为明确声明的 YOLOE-11 协议启用 NHWC RGB 描述符，不放宽其他示例的输入契约。

<a id="troubleshooting"></a>
## 排障

| 现象 | 原因与处理 |
| --- | --- |
| `Invalid tensor quantization scales/zero-points` | 整数输出需要有限正值 SCALE、匹配的通道轴和 zero-point。 |
| `Local float SHA-256 mismatch` | 本地文件与指定摘要不同，核对产物，不能复用原发布摘要。 |
| `No unique YOLOE asset` | target/variant/asset-id 冲突或无资产；用 --list-models 检查，选择匹配的板卡和模型。 |
| `Vocabulary checksum mismatch` | 恢复配套词表，禁止通过重排 label 改类别。 |
| `Unsupported YOLOE dtype` | 使用 float32 输出，或所选 S 模型原生整数头及 SCALE 描述符。 |

如需另行准备 float32 输出模型，请按[转换准备说明](../../conversion/README_cn.md)完成 ONNX 检查、平台校准与编译。

<!-- BEGIN CPU S CONVERSIONS 20261104 -->

## Additional CPU PTQ S profiles (2026-11-04)

These exact trained-checkpoint exports passed the source host gate and the full-output CPU source/CPU SDK gate (three frozen images plus deterministic random input, atol=1e-4, rtol=1e-3). Each target has its own INT16 PTQ, compiler metadata, OE report and checksum in `converted_targets_20261103.json`. Compiler estimates describe conversion; board accuracy, Runtime 1/2 concurrency and C++ 1/2 streams remain not run.

Models and intermediate outputs stay on dev-server. The Mac holds code and metadata only; Archive uploads stream from server files without a local model copy.

| Target | Native variant | Manifest filename | SHA-256 | Bytes |
|---|---|---|---|---:|
| s100 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `6582c867d89472f3b5c6aed29944fb15768fcc07adb376965dd831c617a0ed30` | 167799968 |
| s100p | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-m/yoloe_26n_seg_pf_nashm_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `9358de5bc440818e81cd51fbdf669e68b65dbc32060b95fabc7304e5238ad0f2` | 174226456 |
| s600 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-p/yoloe_26n_seg_pf_nashp_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `bd831c5607a7091c19d63ba4e8ffa0db41d9b818f3a65139550fb19010253efd` | 12553336 |
| s600 | `11s-int16-cal32-cpuptq-s-o1-20261103` | `s:yoloe11_seg:nash-p/yoloe_11s_seg_pf_nashp_640x640_nv12_float_20261103_o1_cpuptq.hbm` | `d0f400a5e1f7d9fe59cbde4b0b0b9841c16b19588d67b660bd7305dfeb5520e5` | 54169136 |

<!-- END CPU S CONVERSIONS 20261104 -->

### 本地转换验证

可通过 Python 入口指定 `--target`、`--variant`、`--model-path` 和 `--local-float-sha256` 验证四板的 v8s/m/l、11s/m/l、26n/s/m/l/x 免提示模型。需要十个浮点输出头。原生 C++ 命令行使用 `--local-float` 与 `--model-sha256`。未收录的组合没有发布资产 ID，不能据此视为已支持。实际执行仍校验板卡、文件摘要与张量。

### X5 本地 INT16 分类头

仅对本地 YOLOE-11/v8 PF 的 s、m、l 规格启用。转换时在原有命令上加
`--target x5 --local-graph --x5-int16-cls --compile`，并用
`--validation-images` 指定独立的验证集。本次 11l、v8s、v8m、v8l 各用 32 张校准图，
11s、11m 各用 64 张。配方使用 O1 和两个编译任务。11l、v8s、v8l
使用自动校准，其余规格使用 max 校准（分位数 0.99999）。编译后用 `hb_model_modifier` 仅移除
`cls_8`、`cls_16`、`cls_32` 的反量化节点，使用生成的
`*_cls_int16.bin` 及其 SHA-256，勿混用中间文件的摘要。

Python 使用 `--local-float-sha256`，C++ 使用 `--local-float --model-sha256`
传入本地模型摘要。仅当三个分类头均为对称、单尺度 INT16 且其余七个头为
FP32 时，才启用此混合输出路径。输入使用全范围 NV12。运行时按真实步长读取
有效通道，在 CPU 上恢复浮点 logits。编译成功后仍需验证板端元数据、双路内存和
完整数据集精度。此选项不会注册发布模型。

### X5 混合精度权重

在仓库根目录使用下列命令。可选规格为 `11s-int16`、`11m-int16`、`11l-int16`、
`v8s-int16`、`v8m-int16`、`v8l-int16`。默认规格保持不变。三路分类头保留 INT16，
其余七个输出为 FP32。11l 双路实测在 320 MiB 专用内存池中仅余 40 KiB，接入相机前请复核内存。

```bash
python3 samples/vision/yoloe/model/download.py --target x5 --variant 11m-int16
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m-int16
```
