[English](README.md) | 简体中文

# YOLOE Python 运行时

<a id="overview"></a>
## Python 推理

运行 YOLOE-v8/11/26 无提示检测与实例分割。`YOLOE` 初始化所选模型的 Runtime，通过 `predict` 返回检测框、分数、类别 ID 与掩码。

<a id="directory"></a>
## 目录结构

```text
python/
├── backend.py  # NV12 绑定、输出校验与 SDK 执行器
├── cli.py  # 参数、预览与结果渲染
├── geometry.py  # DFL 图像缩放与检测框坐标还原
├── spec.py  # 模型选择与配置校验
├── main.py  # 命令行入口：构造模型并调用 predict
├── run.sh  # 定位 Python 入口并转发参数
└── yoloe.py  # 模型阶段、输出头选择与掩码解码
```

<a id="environment"></a>
## 环境

使用 Python 3.10+、NumPy、OpenCV、SciPy 和 PyYAML。实际推理需加载[对应板卡镜像](../../README_cn.md#prerequisites)中的 `hbm_runtime`。

```bash
python3 -m pip install numpy opencv-python scipy pyyaml
```

[X5 十路 FLOAT32 模型](../../model/README_cn.md#converted-x5-11s-2026-11-02)需指定 `--target x5 --variant 11s-native-20261102`。

该版本及 X5 本地 v8s/m/l、E26 使用全范围 NV12。原始 11s/m/l 采用 I420 转换。

<a id="usage"></a>
## 使用

```bash
# cwd: repository root
bash samples/vision/yoloe/model/download.sh --target x5 --variant 11s
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11s
```

准备默认模型后，用 `bash samples/vision/yoloe/runtime/python/run.sh` 自动识别板卡并选择默认变体。以下 X5 自定义命令需先下载 11m。

```bash
# cwd: repository root; first prepare 11m using model/download.sh --target x5 --variant 11m
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m --score-thres 0.35 --resize-type 0
```

成功为 rc=0，JSON 含检测数/类别/分数/结果图路径；rc=2 表示错误。dry-run 只确认选择与契约，SDK 兼容性以实际加载为准。

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | 执行目标；auto 读取本地身份 |
| `--variant` | str | `null` | v8s/m/l、11s/m/l 或 26n/s/m/l/x；按目标推导缺省 |
| `--asset-id` | str | `null` | 精确源发布 ID |
| `--model-path` | str | `null` | 原发布文件或另行转换浮点文件 |
| `--local-float-sha256` | str | `null` | 本地浮点转换文件哈希；必须配合路径 |
| `--test-img` | str | `samples/vision/yoloe/test_data/office_desk.jpg` | 输入 BGR 图片 |
| `--label-file` | str | `samples/vision/yoloe/test_data/classes.names` | 哈希固定的 4585 类词表 |
| `--no-save` | flag | `false` | 默认保存，指定此参数关闭保存 |
| `--img-save-path` | str | `samples/vision/yoloe/outputs/result.jpg` | 叠加框与掩码的输出图片 |
| `--score-thres` | float | `0.25` | sigmoid 概率阈值（E11/v8 ≥，E26 >） |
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

X5 11/v8 先将置信阈值夹紧至 `[1e-6,1-1e-6]`，再转为 logit；S11/26 直接使用给定阈值。

<a id="results"></a>
## 结果

`predict` 返回独立存储的 `Result`。没有检测目标时，框形状为 `[0,4]`，分数与 ID 形状均为 `[0]`。

| 字段 | 形状与含义 |
| --- | --- |
| `Result.boxes` | float32 `[N,4]` 原图 xyxy 像素坐标，裁剪至 `[0,W]`、`[0,H]` |
| `scores` | float32 `[N]` sigmoid 概率 |
| `class_ids` | int64 `[N]` PF 词表索引，需映射为 COCO 类别编号 |
| `masks`（X5 DFL） | `mask_layout="full"`，整图 bool `[N,H,W]` |
| `masks`（S11 和 E26） | `mask_layout="roi"`，每个整数截断框对应一张二值 `uint8 {0, 1}` ROI，宽或高可为零 |

CLI 默认只保存叠加图 `samples/vision/yoloe/outputs/result.jpg`，加 `--no-save` 可跳过。检测框和独立掩码可通过 Python 接口获取。

JSON 包含 `target`、`variant`、`count`、`class_ids`、`scores`、`mask_layout` 和 `image_saved`（图片路径或 `null`）。

<a id="integration-example"></a>
## 集成示例

前提：Python 3.10+ 环境，并已在 X5 上通过 `model/download.sh` 显式准备 11s 模型；板端运行会加载板端 `hbm_runtime` SDK。

```python
# cwd: repository root; on X5 after the explicit model/download.sh step
from samples.vision.yoloe.runtime.python.spec import resolve_selection, SAMPLE_DIR
from samples.vision.yoloe.runtime.python.cli import load_inputs
from samples.vision.yoloe.runtime.python.yoloe import YOLOE, Config
selection = resolve_selection("x5", variant="11s")
image, labels = load_inputs(SAMPLE_DIR / "test_data/office_desk.jpg", SAMPLE_DIR / "test_data/classes.names")
task = YOLOE(selection, Config())
result = task.predict(image)
print(result.boxes.shape, result.mask_layout)
```

配置及校验位于 `spec.py`，与原生启动器共用，不引入图片或 SDK 模块。

`from samples.vision.yoloe.runtime.python.yoloe import Config` 导入方式同样支持。

<a id="stage-io"></a>
## 三阶段接口

`YOLOE(selection, Config(), runner=...)` 使用不可变配置。最后一帧处理完毕后调用 `task.close()`，也可用 `with YOLOE(selection, Config()) as task:` 自动释放执行器。传入自定义执行器时也由模型负责释放。

1. `preprocess` 接受非空 uint8 BGR HWC，返回 `Prepared.tensors` 和本图 `context`。E11/v8 等比缩放时截断尺寸、填充 127，拉伸时用最近邻。E26 对缩放尺寸取整、填充 114。
2. `infer` 仅调用一次推理执行器。请在下一次调用前使用或复制借用的 `RawOutputs`。
3. `postprocess` 按本图上下文中的实际横纵比例还原坐标。整数头按标量或指定轴的 SCALE 参数反量化，float32 头直接使用。分类 logits 在解码时经 sigmoid 转成概率。

| 输入或输出 | 布局 |
| --- | --- |
| X5 | 一维 packed NV12，共 614400 个 uint8 字节 |
| S 系列 | uint8 Y `[1,640,640,1]`、UV `[1,320,320,2]` |
| 步长 8/16/32 | NHWC，cls 4585、box 64（E11/v8）或 4（E26）、mces 32 通道 |
| 共享原型 | NHWC `[1,160,160,32]` |
| S11 发布版 | float32 分类，int32 框和系数，int16 原型 |
| S26 发布版 | int32 分类、框和系数，int8 原型 |

十个输出按完整形状绑定。E11/v8 对四边分别做 16-bin DFL 解码，再做类别内 NMS。E26 直接输出 LTRB 距离（`reg_max=1`），做全局 Top-K，省略 NMS。

- **X5 DFL** 在 160×160 网格按浮点框裁剪 sigmoid 概率。双线性缩放至 640×640，去填充后再双线性缩放到原图，取 `> 0.5` 为前景。
- **S11** 裁剪至有效区域后，用 Lanczos4 缩放二值掩码，可选开运算，最后将非零像素置为 1。
- **E26** 将 logits 插值到 640×640，按零阈值二值化。去除填充后用最近邻还原。

如需查看中间张量，可将上例的 `predict` 替换为以下三步。

```python
prepared = task.preprocess(image)
raw = task.infer(prepared)
result = task.postprocess(raw, prepared.context)
task.close()
```

库 `Config` 的 `do_morph` 默认 False；CLI 在 S11 运行时传入 `do_morph=True`（可用 `--no-morph` 关闭）。

`YOLOE.set_scheduling_params` 将调度参数传给 `runner.set_scheduling_params`。

X5 DFL 接受两种 RGB 形状描述符 `[1,3,640,640]` 与 `[1,640,640,3]`，两者实际仍发送 614400 字节 packed NV12。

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

### 本地模型

四款板卡均可使用 v8s/m/l、11s/m/l 和 26n/s/m/l/x 的本地模型，默认要求十路 FLOAT32 NHWC 输出。

- Python 和启动器传入 `--target`、`--variant`、`--model-path`、`--local-float-sha256`。
- C++ 原生程序传入 `--local-float` 和 `--model-sha256`。清单外模型同样检查板卡、文件摘要与张量。

### X5 本地 INT16 分类头

YOLOE-11/v8 的 s、m、l 混合精度模型见[转换配方](../../conversion/README_cn.md#x5-int16)。使用基础变体名和 `*_cls_int16.bin` 的 SHA-256。

此模式需要三个对称单尺度 SCALE INT16 分类头和七个 FP32 输出头。输入采用全范围 NV12，CPU 按物理步长读取有效通道并恢复浮点 logits。

### X5 混合精度权重

在仓库根目录运行。可选 `11s-int16`、`11m-int16`、`11l-int16`、`v8s-int16`、`v8m-int16` 或 `v8l-int16`。三个分类头为 INT16，其余七个输出为 FP32。

```bash
python3 samples/vision/yoloe/model/download.py --target x5 --variant 11m-int16
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m-int16
```
