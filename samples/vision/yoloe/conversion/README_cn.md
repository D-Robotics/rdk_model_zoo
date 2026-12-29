[English](README.md) | 简体中文

# YOLOE PF 模型转换

<a id="source-model"></a>
## 源模型

从本地 PF 权重导出 ONNX，再生成校准数据和 OpenExplorer（OE）配置。请使用免提示权重，词表固定为 4585 类，步长为 8/16/32，输出包括 32 个掩码系数和原型张量。

`11{s,m,l}` 和 `v8{s,m,l}` 共 6 款模型，覆盖 X5、S100、S100P 和 S600 上的 24 种组合。

> **转换限制（Quarantine）**　`ultralytics==8.4.127` 的 `one2one_cv3` 与 `lrpc.vocab` 错配，影响 `26{n,s,m,l,x}` 的 20 种新转换组合。
>
> 请使用原发布模型。修正上游分支与词表映射后，需重新核对权重与 ONNX 输出、COCO 精度和板端结果。

X5 E11、S E11 和 S E26 浮点配方省略 `remove_node_type` 与 `remove_node_name`，保留浮点输出节点。请与发布的 S 量化输出模型分开保存。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── recipes/                       # 各板卡的编译 YAML
├── tests/                         # 导出与检测头对照测试
├── converted.json                 # S100 26n 配方与摘要
├── converted_targets_20261103.json # 各板卡 CPU PTQ 配置
├── calibration.py                 # 选图与张量转换
├── configuration.py               # OE 配置
├── contract.py                    # 板卡与计算图检查
├── export.py                      # 权重导出 ONNX
├── export_heads.py                # 稠密输出头导出与对照
├── prepare.py                     # 校准和编译入口
├── UPSTREAM_NOTICE.md             # 权重摘要与许可说明
├── licenses/                      # 上游许可
├── requirements-export.txt        # 导出依赖
└── requirements-host.txt          # 准备依赖
```

<a id="toolchain-targets"></a>
## 工具链与目标

| `--target` | `--variant` | March | 编译器 | 校准数据 |
| --- | --- | --- | --- | --- |
| x5 | 11s、11m、11l | bayes-e | `hb_mapper makertbin` | RGB float32 原始二进制，0..255 |
| s100 | 11s/m/l | nash-e | `hb_compile` | NPY RGB float32，0..1 |
| s100 | 26n、26s、26m、26l、26x | nash-e | `hb_compile` | NPY RGB float32，0..1 |
| s100p | 26n、26s、26m、26l、26x | nash-m | `hb_compile` | NPY RGB float32，0..1 |
| x5 | v8s/m/l, 11s/m/l, 26n/s/m/l/x (`--local-graph`) | bayes-e | `hb_mapper makertbin` | RGB float32 原始二进制，0..255 |
| s100 | v8s/m/l, 11s/m/l, 26n/s/m/l/x (`--local-graph`) | nash-e | `hb_compile` | NPY RGB float32，0..1 |
| s100p | v8s/m/l, 11s/m/l, 26n/s/m/l/x (`--local-graph`) | nash-m | `hb_compile` | NPY RGB float32，0..1 |
| s600 | v8s/m/l, 11s/m/l, 26n/s/m/l/x (`--local-graph`) | nash-p | `hb_compile` | NPY RGB float32，0..1 |

ONNX 输入为固定的 RGB float32 `[1,3,640,640]`，板端输入为 NV12。使用 `--local-graph` 准备清单外的本地模型。

- **X5** 使用 `--opset 11` 和 11s YAML，编译 11l 时需核对两处 attention 配置。
- **S 系列**使用 `--opset 17`。E26 使用 OE 3.7.0 CPU 容器。E11 量化配方需要 D-Robotics OpenExplorer >= 3.0.31 和 Ultralytics >= 8.3.0。
- **浮点导出**使用 `requirements-export.txt` 指定的版本。

- [OE 环境文档](https://developer.d-robotics.cc/rdk_doc/rdk_s/Advanced_development/toolchain_development/overview) 与[工具链下载](https://toolchain.d-robotics.cc/)。

主机准备使用 Python 3.10+，建议独立环境：

```bash
# cwd: repository root
python3 -m pip install -r samples/vision/yoloe/conversion/requirements-host.txt
python3 samples/vision/yoloe/conversion/prepare.py --help
```

主机依赖用于计算图检查、图片处理和 YAML。按需另装 OE、PyTorch、Ultralytics 和 ONNX Runtime。编译时保留对应 OE 环境中的编译器依赖。

<a id="export"></a>
## 导出

[export.py](export.py) 加载已经存在的本地 PF 权重，核对头类型、尺寸和有序词表，在新目录保存导出结果。

1. 克隆 [YOLOE](https://github.com/um-assn/yoloe.git)，在克隆目录中执行 `pip install -r requirements.txt && pip install ultralytics`。
2. 用 `wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11s-seg-pf.pt` 下载权重。其他规格将 `11s` 换成 `11m` 或 `11l`。
3. S E11 量化路线可用 [Model Zoo 导出脚本](https://github.com/D-Robotics/rdk_model_zoo/blob/main/demos/Seg/YOLOE-11-Seg-Prompt-Free/YOLOE-11-Seg-Prompt-Free_YUV420SP/cauchy_yoloe11segPF_export.py) 做等价模块替换，无需重训。

先安装独立的导出依赖，其中 Ultralytics 固定为 E26 配方使用的版本：

```bash
# cwd: repository root; use a separate CPU export environment
python3 -m pip install -r samples/vision/yoloe/conversion/requirements-export.txt
python3 samples/vision/yoloe/conversion/export.py --help
python3 samples/vision/yoloe/conversion/export.py \
  --opset 11 --weights-sha256 292bdf157a9ec7315f34b567cb93467c5043cd1889a1cc18abbfdeb88d7a948d \
  --weights /work/checkpoints/yoloe-11s-seg-pf.pt --variant 11s \
  --output-dir /work/export11s --test-image samples/vision/yoloe/test_data/office_desk.jpg
python3 samples/vision/yoloe/conversion/export.py \
  --opset 17 --weights-sha256 292bdf157a9ec7315f34b567cb93467c5043cd1889a1cc18abbfdeb88d7a948d \
  --weights /work/checkpoints/yoloe-11s-seg-pf.pt --variant 11s \
  --output-dir /work/export11s-s --test-image samples/vision/yoloe/test_data/office_desk.jpg
```

### 导出参数

- 必填 `--weights`、`--variant` 和新目录 `--output-dir`。导出器只读本地权重，不下载或编译。失败时不保留部分文件，退出码非零，已处理的校验错误返回 2。
- 11 种变体（v8s/m/l、11s/m/l、26n/s/m/l/x）均有内置摘要。11s 实测摘要与 11s/X5、26n/S100 输入版本见 [UPSTREAM_NOTICE.md](UPSTREAM_NOTICE.md)。自定义权重用 `--weights-sha256` 指定可信摘要。
- `--threads` 为正整数，默认 2。建议传入 `--test-image`，省略时使用 seed-0 CPU 随机张量。
- 可重复传入 `--validation-image <图像>` 增加实图。加 `--validate-random` 可在测试图之外加入 seed-0 随机输入。

| 家族 | 分支 | 框预测 | 默认 opset |
| --- | --- | --- | --- |
| v8 / E11 | cv2/cv3/cv5 | DFL16 | 11 |
| E26 | one2one | 直接 LTRB | 17 |

S 系列 v8/E11 需加 `--opset 17` 重新导出。Linear 词表权重按等价的 1×1 稠密卷积执行，保留权重参数与已有词表卷积。

导出器保留骨干网络层连接和 `model.<index>` 节点名，供 X5 attention 配置使用。

### 核对稠密输出

所有输入使用同一份 ONNX 图，十路 NHWC 输出保留全部 anchor，不筛选候选。硬件 march 在准备及编译时选择。

1. 将全部原始 anchor、Top-K 前解码张量和原型与上游静态 PF 头比较（rtol/atol 1e-4）。
2. 检查 ONNX 图，设置 `ORT_DISABLE_ALL` 关闭 CPU 融合。将 ONNX Runtime CPU 的十路输出与 PyTorch 对照（rtol/atol 2e-3）。
3. E26 按 `(anchor, class)` 逐项比较，增加或丢失均失败。舍入导致的次序变化记入 `order_identical=false` 和 `reordered_rows`。

输出为 `yoloe_<variant>_seg_pf.onnx`、`yoloe_<variant>_seg_pf.names` 和 `export.json`。

JSON 包含各输入结果、权重/输入/ONNX/词表摘要、依赖版本及逐输出最大绝对误差。全部通过后写入 `status=float_checked`。

CPU 单图对照使用 E11s/m/l、E26n/s/m/l/x 八种权重和 `office_desk.jpg`。

E26 m/l/x 分别有 2/4/2 行 Top-K 名次变化，选中的 `(anchor, class)` 集合相同。请用评估器单独测量数据集精度与 BIN/HBM 推理指标。

`prepare.py` 执行 ONNX checker，拒绝外置张量文件和动态形状，并要求词表与 [classes.names](../test_data/classes.names) 逐字节一致。输出按唯一形状识别，不依赖物理输出排列：

| 角色 | E11 NHWC 形状 | E26 NHWC 形状 |
| --- | --- | --- |
| 分类，步长 `s` | `[1,640/s,640/s,4585]` | 同左 |
| 框，步长 `s` | `[1,640/s,640/s,64]` | `[1,640/s,640/s,4]` |
| 掩码系数，步长 `s` | `[1,640/s,640/s,32]` | 同左 |
| 原型 | `[1,160,160,32]` | 同左 |

`s` 取 8、16、32，共十个 float32 输出。`variant_declared` 记录调用者声明的规格。请将导出元数据与准备目录一并保存，再用评估器核对类别语义。

<a id="calibration"></a>
## 校准

用 `--cal-images` 指定有代表性的 JPG/JPEG/PNG/BMP 图片。脚本递归按相对路径排序，等间隔选取最多 `--sample-count` 张（默认 100）。不足 20 张会警告，入选图片无法读取则终止。

加 `--validation-images /work/val2017` 可检查校准集与验证集，SHA-256 重合即终止。

几何处理与运行时共用：E11 按截断后的缩放尺寸 letterbox、填充 127；E26 对缩放尺寸四舍五入、填充 114。均从 BGR 转 RGB、HWC 转 NCHW。工具链要求的范围与格式不同：

- **X5：** `.bin` 为无文件头的 float32 原始二进制，范围 0..255。`preprocess_on=False`、`norm_type=data_scale`、`scale_value=1/255` 描述 Mapper 融合归一化的方式，见 [X5 校准规则](https://developer.d-robotics.cc/oe_x5_doc/cn/oe_mapper/source/ptq/ptq_usage/prepare_calibration_data.html)。
- **S：** `.npy` 保存与原浮点模型一致的 0..1 float32。运行时 NV12 图像仍需要 `scale_value=1/255`；校准 NPY 和运行时图片是不同输入阶段，不是重复归一化，见 [S 校准规则](https://developer.d-robotics.cc/oe_s_doc/guide/ptq/ptq_usage/prepare_data)。

```bash
# cwd: repository root; all /work paths are user-supplied inputs or new outputs
python3 samples/vision/yoloe/conversion/prepare.py \
  --onnx /work/export11s-s/yoloe_11s_seg_pf.onnx \
  --names /work/export11s-s/yoloe_11s_seg_pf.names \
  --target s100 --variant 11s --cal-images /work/calibration-images \
  --sample-count 100 --output-dir /work/yoloe11s-s100-config
```

仅准备时返回 `status=config_only`。X5 请使用 `/work/export11s` 下的 opset 11 文件并指定 `--target x5`。

每次执行都需新目录，包括后续编译。准备失败会清理临时文件。编译失败时保留日志和状态。

<a id="compile"></a>
## 编译

在匹配的 OE 环境加 `--compile`。可选 `--compiler` 仅接受可执行文件路径，不接受一段 shell 命令。例如：

```bash
# cwd: repository root inside the S OE environment
python3 samples/vision/yoloe/conversion/prepare.py \
  --onnx /work/export11s-s/yoloe_11s_seg_pf.onnx \
  --names /work/export11s-s/yoloe_11s_seg_pf.names \
  --target s100 --variant 11s --cal-images /work/calibration-images \
  --output-dir /work/yoloe11s-s100-build --compile
```

在编译容器中准备文件，确保 YAML 里的 ONNX、词表和校准数据绝对路径可访问。编译器在准备目录执行以下命令。

- S 系列使用 `hb_compile -c <absolute config.compiled.yaml>`
- X5 使用 `hb_mapper makertbin --model-type onnx --config <absolute config.compiled.yaml>`

`conversion.json` 中的 `compiler.cwd` 和 `compiler.argv` 相对于报告目录。

`compiler.config_sha256` 对应保留临时目录路径的原始快照 `config.compiled.yaml`。

复用时使用顶层 `config_sha256` 对应的 `config.yaml`。

E26 配方验证所用的 S OE 3.7.0 CPU 容器：

```bash
REPO_DIR=/path/to/rdk_model_zoo
docker run --rm -it --shm-size=2g \
  -v "$REPO_DIR":/workspace \
  -w /workspace \
  --entrypoint /bin/bash \
  registry.d-robotics.cc/deliver/ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0
```

| 策略 | X5 v8 / E11 / E26 | S v8 / E11 | S E26 |
| --- | --- | --- | --- |
| 校准 | default | default，Softmax int8 | KL，全部节点 int8 |
| 编译 | latency、O3、core 1、jobs 4 | latency、O2、core 1、jobs 4 | latency、O2、core 1、jobs 4 |
| Padding | pyramid 输入 | 输入无 padding，允许输出 padding | 输入无 padding，允许输出 padding |
| 删除输出节点请求 | 无 | 无 | 无 |

### X5 attention 设置

仅对 ONNX 图中存在的节点应用 INT16 配置。缺少节点时会逐项提示 `source attention node absent:...`。

- 全部 E11 规格需要 `/model.10/m/m.0/attn/Softmax`。
- 11l 另需 `/model.10/m/m.1/attn/Softmax`。

### S E11 编译选项

上游量化配方为 `config_ultralytics_YOLOE_Seg_YUV420SP_NV12.yaml`。

| 选项 | 量化配方 |
| --- | --- |
| 输入 | NV12，`scale_value 0.003921568627451` |
| 校准 | 默认校准，softmax-int8 `quant_config` |
| 编译 | latency/O2，`jobs: 15`、`advice: 1` |
| 填充 | 输入和输出均无填充 |

`remove_node_name` 沿用 v8 路径（`/model.23/...`），与 YOLOE-11 的检测头路径 `/model.22/...` 不匹配。

浮点配方使用 4 个编译任务，允许输出填充，省略 advice 和输出删除配置。

- 边界算子的处理见 [S 模型修改规则](https://developer.d-robotics.cc/oe_s_doc/guide/model_deployment_guidance/model_deployment_principle_process/model_modify)。编译后请核对实际输出类型。

<a id="x5-int16"></a>
### X5 本地 INT16 分类头

本地 YOLOE-11/v8 PF 的 s、m、l 规格加 `--target x5 --local-graph --x5-int16-cls --compile`。用 `--validation-images` 指定独立验证集。

编译使用 O1 和两个任务。各规格按下表选取校准图片。

| 变体 | 校准图数量 | 校准方法 |
| --- | ---: | --- |
| 11s、11m | 64 | max，分位数 0.99999 |
| 11l、v8s、v8l | 32 | 自动 |
| v8m | 32 | max，分位数 0.99999 |

`hb_model_modifier` 只移除 `cls_8`、`cls_16`、`cls_32` 的反量化节点。使用生成的 `*_cls_int16.bin` 的 SHA-256。

Python 用 `--local-float-sha256` 传入摘要，C++ 用 `--local-float --model-sha256`。

运行时使用全范围 NV12，CPU 按实际步长恢复 logits。板端应有三个对称单尺度 SCALE INT16 分类头与七个 FP32 输出头。请分别检查双路内存和完整验证集精度。

<a id="validation"></a>
## 验证

| 退出码 | 含义 |
| --- | --- |
| 0 | 准备完成或编译器返回 0 且产物非空 |
| 1 | 编译失败或缺失产物 |
| 2 | 输入无效、缺少依赖或编译器 |

成功编译后报告为 `compiled_unverified`，`observed_output_dtype=null`。`board` 和 `dataset_accuracy` 留空。推理前请核验运行时元数据。

对已发布的 X5 E11 制品，用 `hb_perf` 可视化加 `hrt_model_exec model_info` 检查验证（准备 BIN 后在匹配的 X5 镜像中运行）：

```bash
hb_perf samples/vision/yoloe/model/x5/yoloe_11s_seg_pf_bayese_640x640_nv12.bin
hrt_model_exec model_info --model_file samples/vision/yoloe/model/x5/yoloe_11s_seg_pf_bayese_640x640_nv12.bin
```

使用本地浮点配方时，检查目标板卡、NV12 输入和十路 NHWC float32 输出。用代表性图片逐路对照浮点模型，再按 `conversion.json` 的制品摘要选择本地文件。

```bash
# cwd: repository root on the matching board; replace the path and digest
python3 samples/vision/yoloe/runtime/python/main.py \
  --target s100 --variant 11s --model-path /work/model.hbm \
  --local-float-sha256 REPLACE_WITH_64_HEX_SHA256
```

<a id="artifacts"></a>
## 产物

- 准备目录包含 `source/model.onnx`、`source/classes.names`、`calibration/`、`calibration.json`、`config.yaml` 和 `conversion.json`。SHA-256 覆盖原图、张量、ONNX、词表与 YAML。
- 编译另将 stdout/stderr 合并写入 `compile.log`，记录 argv/cwd、UTC 起止时间和退出码。成功时 `conversion.json` 记录产物路径、摘要和字节数。

预期路径为 `compiler_output/yoloe_<variant>_seg_pf_<march-without-hyphen>_640x640_nv12_float.bin`（X5）或 `.hbm`（S）。

本地转换与[原始发布制品](../model/README_cn.md)分开保存，运行时指定生成模型的路径和摘要。

<a id="known-gaps"></a>
## 准备要求

- 导出对照使用未优化的 CPU 图。请单独验证优化引擎和更多输入，并用实际计算图验证 X5 11m/11l 编译。
- 导出时检查权重尺寸与标签。SDK 构建见 [C++ 指南](../runtime/cpp/README_cn.md)，类别映射与计分见[评估器](../evaluator/README_cn.md)。

每次转换保存本地权重、导出 ONNX 和生成 HBM 的 SHA-256。原始量化输出路线与浮点输出路线分别保存制品记录。

## S100 配方复现（2026-11-03）

S100/nash-e O1 配方使用相对工作目录的路径。`converted.json` 另存实际执行时使用绝对路径的 YAML 摘要。

- `model`: [26n_native_cal32_20261103_o1_s100_model.yaml](recipes/26n_native_cal32_20261103_o1_s100_model.yaml)

历史 26n 配方使用 8.4.127，受[转换限制](#source-model)约束。请保留十个输出及词表检查。

`prepare.py --target s100 --variant 26n --sample-count 32` 使用单独冻结的 32 图目录和独立 O1 文件名。200 图 KL 配置超出 40 GiB 内存上限。

复现配方时，请在 OE 3.7.0 容器的工作目录逐个编译组件。

```bash
HBTL_THREAD_NUM=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 NVIDIA_TF32_OVERRIDE=0 hb_compile -c /path/to/recipe.yaml
```

## S 系列模型规格（2026-11-03）

每个目标使用自己的 PTQ、BC、完整 NodeInfo 和最终 OE。内部 INT16 配置不能替代实际公共 dtype；使用 float32 输出绑定。

具体配方及 SHA 见 [converted_targets_20261103.json](converted_targets_20261103.json)。

- `s100 / 26n-native-cal32-cpuptq-20261103-o1 / model`: [26n_native_cal32_cpuptq_20261103_o1_s100_model.yaml](recipes/26n_native_cal32_cpuptq_20261103_o1_s100_model.yaml)
- `s100p / 26n-native-cal32-cpuptq-20261103-o1 / model`: [26n_native_cal32_cpuptq_20261103_o1_s100p_model.yaml](recipes/26n_native_cal32_cpuptq_20261103_o1_s100p_model.yaml)
- `s600 / 26n-native-cal32-cpuptq-20261103-o1 / model`: [26n_native_cal32_cpuptq_20261103_o1_s600_model.yaml](recipes/26n_native_cal32_cpuptq_20261103_o1_s600_model.yaml)

### S 系列 CPU PTQ 配方（2026-11-04）

固定权重，用三张固定实图和确定性随机输入对比 CPU 源模型与 SDK 的全部输出（`atol=1e-4`、`rtol=1e-3`）。编译估算及首张校准图的 NodeInfo 用于量化诊断。

INT16 PTQ 规格见[模型文件和摘要](../model/README_cn.md#cpu-ptq)。

另见 [S600 11s 配方](recipes/11s_int16_cal32_cpuptq_s_o1_20261103_s600_model.yaml)。

### 本地 PF 图转换

使用 `--local-graph` 可为 X5、S100、S100P、S600 准备 YOLOE-v8 s/m/l、YOLOE-11 s/m/l 或 YOLOE-26 n/s/m/l/x 的转换配置。

该模式校验图和固定的 4,585 类词表，保留空的 `source_asset_id`，不注册下载项。请在仓库根目录使用已核验的本地导出文件运行以下示例。

```bash
python3 -m samples.vision.yoloe.conversion.prepare --local-graph --target x5 --variant 11s --onnx /work/export11s/yoloe_11s_seg_pf.onnx --names /work/export11s/yoloe_11s_seg_pf.names --cal-images train --sample-count 32 --output-dir pf-x5
```

X5 使用 opset 11 和原始 RGB float32（0 到 255）。S100、S100P、S600 使用 opset 17 和 NPY（0 到 1）。E26 均填充 114。

在对应 OE 环境中加 `--compile` 编译，再到目标板检查输出。
