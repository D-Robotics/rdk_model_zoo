[English](README.md) | 简体中文

# YOLOE PF 模型转换

X5 使用 `--opset 11`，S 系列使用 `--opset 17`。11 档 PF 均按变体校验内置 SHA-256。自定义权重用 `--weights-sha256` 指定可信摘要。示例摘要来自 `UPSTREAM_NOTICE.md`，11s 为实测摘要。准备时加 `--validation-images /work/val2017`，校准图与验证图 SHA-256 重合即终止。

本批通过验证的 6 档 PF 为 `11{s,m,l}` 和 `v8{s,m,l}`，覆盖 X5、S100、S100P、S600 共 24 种组合。历史目录中的已发布资产保留原有版本和验证范围。

> **隔离警告（Quarantine）**　暂停使用 `26{n,s,m,l,x}` 这 5 档的新增转换结果。`ultralytics==8.4.127` 中 `one2one_cv3` 与 `lrpc.vocab` 错配，影响全部 20 种组合。须修正上游分支与词表的对应关系，重新通过权重与 ONNX 数值对照、COCO 精度及板端验证后才能解除隔离。

<a id="source-model"></a>
## 源模型

本目录从**已经导出到本地**的 YOLOE PF ONNX 生成校准数据和可核查的 OE 配置，不自动下载权重。11 系列使用 DFL16，26 系列直接输出 LTRB；两者都有固定顺序的 4585 类词表、三个步长（8/16/32）、32 个掩码系数和原型输出。文本提示、视觉提示模型不适用。

三条路线（X5 E11、S E11、S E26）的配方均在下文提供。统一准备入口不请求 `remove_node_type`/`remove_node_name`，以此保留浮点输出节点。已发布 S 制品输出为量化数据，与本地重新生成的浮点模型分开保存。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── recipes/
├── tests/
├── converted.json
├── converted_targets_20261103.json
├── calibration.py  # Python 脚本
├── configuration.py  # Python 脚本
├── contract.py  # Python 脚本
├── export.py  # Python 脚本
├── export_heads.py  # Python 脚本
├── prepare.py  # Python 脚本
├── requirements-export.txt  # 源码或数据文件
└── requirements-host.txt  # 源码或数据文件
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

ONNX 输入固定为 `[1,3,640,640]` RGB float32，运行时输入为 NV12。标有 `--local-graph` 的行表示独立于发布清单的本地浮点输出路线。X5 配方提供 11s YAML，并说明 11l 需增加第二个 attention 配置；应用到真实模型仍需实际编译验证。各路线的工具链版本：S E26 配方使用经过验证的 OE 3.7.0 CPU 容器；S E11 量化路线要求 D-Robotics OpenExplorer >= 3.0.31、Ultralytics >= 8.3.0；浮点导出路线的依赖固定在 `requirements-export.txt` 中。

通用 OE 资源：[OE 环境文档](https://developer.d-robotics.cc/rdk_doc/rdk_s/Advanced_development/toolchain_development/overview) 与[工具链下载](https://toolchain.d-robotics.cc/)。

主机准备使用 Python 3.10+，建议独立环境：

```bash
# cwd: repository root
python3 -m pip install -r samples/vision/yoloe/conversion/requirements-host.txt
python3 samples/vision/yoloe/conversion/prepare.py --help
```

这些依赖仅用于 ONNX 检查、图片处理和 YAML，不安装 OE、PyTorch、Ultralytics 或 ONNX Runtime。编译时进入对应 X5/S OE 环境，按需补充准备依赖；不要直接覆盖工具链环境自身的编译依赖。

<a id="export"></a>
## 导出

统一 [export.py](export.py) 加载已经存在的本地 PF 权重，核对头类型、尺寸和有序词表，在新目录保存导出结果。

权重获取：克隆上游 YOLOE 仓库（<https://github.com/um-assn/yoloe.git>），执行 `pip install -r requirements.txt && pip install ultralytics`，再从 Ultralytics assets release 下载 PF 权重，例如 `wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11s-seg-pf.pt`（其他 E11 尺寸把 `11s` 换成 `11m`/`11l`）。S E11 量化路线另可使用 Model Zoo 导出脚本 <https://github.com/D-Robotics/rdk_model_zoo/blob/main/demos/Seg/YOLOE-11-Seg-Prompt-Free/YOLOE-11-Seg-Prompt-Free_YUV420SP/cauchy_yoloe11segPF_export.py>，以等价模块替换方式完成导出、无需重训。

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

`--weights`、`--variant`、`--output-dir` 必填；支持 v8s/m/l、11s/m/l、26n/s/m/l/x 共 11 种变体。`--threads` 默认 2，必须为正整数。不传 `--test-image` 时使用 seed 0 的 CPU 随机输入；建议提供图片，让对照结果更有实际意义。不隐式下载权重或编译，拒绝复用已有输出目录。导出失败非零退出（已处理的输入/校验错误为 2），失败时不会发布部分文件。

v8 和 E11 使用 cv2/cv3/cv5 分支与 DFL16，E26 使用 one2one 分支和直接 LTRB。默认 opset 分别为 11 和 17。S 系列的 v8/E11 需用 `--opset 17` 重新导出。Linear 词表权重以等价 1×1 卷积执行，不替换权重参数；已有词表卷积直接保留。原始头返回全部 anchor 和十个 NHWC 张量，不做 proposal 筛选。骨干网络的层连接和 `model.<index>` 节点名保留，供 X5 attention 配置识别。

两类模型都先将全部原始 anchor、Top-K 前的解码张量和原型与上游静态 PF 头比较（rtol/atol 1e-4），再检查 ONNX 图，并将十个 ONNX Runtime CPU 输出与 PyTorch 比较（rtol/atol 2e-3）。比较时设置 `ORT_DISABLE_ALL`，在关闭 CPU 融合的条件下检查导出图。生成 `yoloe_<variant>_seg_pf.onnx`、`yoloe_<variant>_seg_pf.names`、`export.json`；记录包含权重、输入、ONNX、词表哈希、依赖版本、逐输出最大绝对误差和 `status=float_checked`。导出与平台无关、不写入硬件 march；march 由后续按目标准备与编译步骤选择。

E26 还要求选中的 `(anchor, class)` 集合与上游完全一致，再按这个身份比较选中值。浮点舍入引起的名次变化记录在 `order_identical=false` 和 `reordered_rows` 中。即使分数接近，只要新增/遗漏 anchor 或类别就失败。导出接口提供稠密张量；最终 Top-K 排序通过运行时及数据集评估器测量。

以 E11s/m/l 与 E26n/s/m/l/x 八种权重及随附 `office_desk.jpg` 进行的参考性浮点导出对照，在 E26 m/l/x 上分别观察到 2/4/2 行 Top-K 名次变化，选中的 `(anchor, class)` 集合保持一致。该对照在 CPU 上使用单张图片。数据集精度及编译后 BIN/HBM 推理指标通过评估器测量。

`prepare.py` 执行 ONNX checker，拒绝外置张量文件和动态形状，并要求词表与 [classes.names](../test_data/classes.names) 逐字节一致。输出按唯一形状识别，不依赖物理输出排列：

| 角色 | E11 NHWC 形状 | E26 NHWC 形状 |
| --- | --- | --- |
| 分类，步长 `s` | `[1,640/s,640/s,4585]` | 同左 |
| 框，步长 `s` | `[1,640/s,640/s,64]` | `[1,640/s,640/s,4]` |
| 掩码系数，步长 `s` | `[1,640/s,640/s,32]` | 同左 |
| 原型 | `[1,160,160,32]` | 同左 |

`s` 取 8、16、32，共十个 float32 输出。形状一致证明的是张量接口；权重尺寸、架构、标签语义与精度由导出器检查和评估器验证。报告用 `variant_declared` 标记此阶段的尺寸为调用者声明；请将导出元数据与准备目录一并保存。

本次发布候选可重复传入 `--validation-image <图像>` 增加真实图像，并用
`--validate-random` 在 `--test-image` 之外加入原生 seed-0 随机输入。所有输入检查
同一份 ONNX 图，保留原有全部 raw anchors、解码、prototype 与 E26 Top-K 身份集合
门禁。`export.json` 逐例记录计划和结果，所有输入通过后才写 `status=float_checked`；
原有单图/默认行为保持可用。11s/X5 与 26n/S100 历史导出的公开输入版本与许可见
[UPSTREAM_NOTICE.md](UPSTREAM_NOTICE.md)。

<a id="calibration"></a>
## 校准

通过 `--cal-images` 提供有代表性的 JPG/JPEG/PNG/BMP 图片。脚本递归按相对路径排序，以等间隔索引选择最多 `--sample-count` 张（默认 100）。不足 20 张会记录警告；被选中的图片无法读取则失败。合成测试图片不能作为模型精度校准集。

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

该命令只做准备，报告 `status=config_only`，不调用编译器。X5 使用 `/work/export11s` 中的 opset 11 文件并选择 `--target x5`，其他尺寸按表选择。每次调用都要求新的输出目录，后续加编译也不能复用旧目录；准备失败时清理临时目录。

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

实际命令为 S 的 `hb_compile -c <absolute config.compiled.yaml>` 或 X5 的 `hb_mapper makertbin --model-type onnx --config <absolute config.compiled.yaml>`，cwd 为准备目录。YAML 以绝对路径引用 ONNX、词表和校准输入；请在编译器可见的文件系统/容器内完成准备，确保所有被引用的输入在容器内可访问。

`conversion.json` 中的 `compiler.cwd` 和 `compiler.argv` 按报告目录归一化。`compiler.config_sha256` 对应保留临时目录路径的原始快照 `config.compiled.yaml`。复用时使用顶层 `config_sha256` 对应的 `config.yaml`。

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

X5 只为真实 ONNX 中存在的节点添加 int16 attention 配置：所有 E11 尺寸使用 `/model.10/m/m.0/attn/Softmax`，11l 另需 `/model.10/m/m.1/attn/Softmax`。每个缺失节点都会在 `source attention node absent:...` 警告中单独列出。请使用与目标网络匹配的节点配置。上游 S E11 量化配方 `config_ultralytics_YOLOE_Seg_YUV420SP_NV12.yaml` 的设置为：NV12 运行时输入、`scale_value 0.003921568627451`、默认校准加 softmax-int8 的 `quant_config`、latency/O2、`jobs: 15`、`advice: 1`、输入/输出无 padding；其生效的 `remove_node_name` 名单沿用 v8 头部编号（`/model.23/...`），而 YOLOE-11 的头在 `/model.22/...` 下，这些删除名与 11 系列图不匹配。本浮点路线使用 4 个编译任务，允许输出 padding，省略 advice 和输出删除配置。相关选项删除边界算子的含义见 [S 模型修改规则](https://developer.d-robotics.cc/oe_s_doc/guide/model_deployment_guidance/model_deployment_principle_process/model_modify)。不删除表达浮点输出意图，最终仍须读取编译制品的真实元数据。

<a id="validation"></a>
## 验证

退出码：准备完成或编译退出 0 且产生非空文件时为 0；捕获到编译失败或缺失制品为 1；输入无效、依赖/编译器缺失为 2。编译成功仅报告 **`compiled_unverified`**，保留 `observed_output_dtype=null`，`board` 与 `dataset_accuracy` 不设值。推理前通过运行时元数据检查输出类型。

对已发布的 X5 E11 制品，用 `hb_perf` 可视化加 `hrt_model_exec model_info` 检查验证（准备 BIN 后在匹配的 X5 镜像中运行）：

```bash
hb_perf samples/vision/yoloe/model/x5/yoloe_11s_seg_pf_bayese_640x640_nv12.bin
hrt_model_exec model_info --model_file samples/vision/yoloe/model/x5/yoloe_11s_seg_pf_bayese_640x640_nv12.bin
```

检查编译制品的实际元数据，并用代表性输入比较十个输出与浮点模型。统一运行时进一步检查目标板卡、NV12 输入和十个 NHWC float32 输出角色；整数输出、形状或平台不符直接拒绝，不在后处理中加入手动反量化。使用 `conversion.json` 中制品摘要显式指定本地文件：

```bash
# cwd: repository root on the matching board; replace the path and digest
python3 samples/vision/yoloe/runtime/python/main.py \
  --target s100 --variant 11s --model-path /work/model.hbm \
  --local-float-sha256 REPLACE_WITH_64_HEX_SHA256
```

<a id="artifacts"></a>
## 产物

每个准备目录包含 `source/model.onnx`、`source/classes.names`、`calibration/`、`calibration.json`、`config.yaml`、`conversion.json`。记录以 SHA-256 绑定原图、生成张量、ONNX、词表和 YAML。编译额外保存 stdout/stderr 合并完整日志 `compile.log`，记录精确 argv/cwd、UTC 起止时间和退出码；成功时在 `conversion.json` 写制品路径、哈希及字节数。

预期路径为 `compiler_output/yoloe_<variant>_seg_pf_<march-without-hyphen>_640x640_nv12_float.bin`（X5）或 `.hbm`（S）。本地转换与[原始发布制品](../model/README_cn.md)分开保存，运行时指定生成模型的路径和摘要。

<a id="known-gaps"></a>
## 准备要求

浮点 S HBM 通过上述本地路线生成；当前没有发布浮点 S HBM，已发布的量化 S 制品属于不同输入。导出对照在未优化的 ONNX Runtime CPU 上执行；优化引擎行为、更多输入与 X5 11m/11l 编译需自行运行验证。图接口校验不识别错误标注的权重尺寸或标签语义，这部分由导出器检查和评估器覆盖。[C++ 运行时](../runtime/cpp/README_cn.md)的 SDK 构建与板端执行见其指南。[统一评估器](../evaluator/README_cn.md)提供显式数据集映射与计分。

每次转换保存本地权重、导出 ONNX 和生成 HBM 的 SHA-256。原始量化输出路线与浮点输出路线分别保存制品记录。

## 本轮 S100 复现（2026-11-03）

本轮新增配方采用上面的独立 variant、S100/nash-e 和 O1；旧配方保留。配方使用相对工作目录，实际执行的绝对路径 YAML 摘要另存于 `converted.json`。

- `model`: [26n_native_cal32_20261103_o1_s100_model.yaml](recipes/26n_native_cal32_20261103_o1_s100_model.yaml)

> **历史 26n 配方（已隔离）。** 当时的 8.4.127 导出保留了十个输出与词表一致性检查。原生 `prepare.py --target s100 --variant 26n --sample-count 32` 读取单独冻结的32图目录。200图 KL 尝试因40 GiB内存上限终止，修改校准集后另建本轮尝试，使用独立 O1 文件名。

在匹配 OE 3.7.0 容器中从工作目录运行 `HBTL_THREAD_NUM=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 NVIDIA_TF32_OVERRIDE=0 hb_compile -c /path/to/recipe.yaml`，每件模型分别编译。板端各项数据仍为 `not-run`。

<!-- converted-all-20261103 -->

## 本轮 S 系列转换规格（2026-11-03）

每个目标使用自己的 PTQ、BC、完整 NodeInfo 和最终 OE。内部 INT16 配置不能替代实际公共 dtype；本轮按已读取的 float32 输出绑定。具体配方及 SHA 见 [converted_targets_20261103.json](converted_targets_20261103.json)。

- `s100 / 26n-native-cal32-cpuptq-20261103-o1 / model`: [26n_native_cal32_cpuptq_20261103_o1_s100_model.yaml](recipes/26n_native_cal32_cpuptq_20261103_o1_s100_model.yaml)
- `s100p / 26n-native-cal32-cpuptq-20261103-o1 / model`: [26n_native_cal32_cpuptq_20261103_o1_s100p_model.yaml](recipes/26n_native_cal32_cpuptq_20261103_o1_s100p_model.yaml)
- `s600 / 26n-native-cal32-cpuptq-20261103-o1 / model`: [26n_native_cal32_cpuptq_20261103_o1_s600_model.yaml](recipes/26n_native_cal32_cpuptq_20261103_o1_s600_model.yaml)

原始浮点门禁的阈值、真实输入和 checkpoint 绑定保持不变。编译估算及首条校准输入的 NodeInfo 诊断不作为数据集精度或板端性能。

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

### 本地 PF 图转换

使用 `--local-graph` 可为 X5、S100、S100P、S600 准备 YOLOE-v8 s/m/l、YOLOE-11 s/m/l 或 YOLOE-26 n/s/m/l/x 的转换配置。该模式校验图和固定的 4,585 类词表，保留空的 `source_asset_id`，不注册下载项。请在仓库根目录运行。以下示例使用已核验的本地导出文件。

```bash
python3 -m samples.vision.yoloe.conversion.prepare --local-graph --target x5 --variant 11s --onnx /work/export11s/yoloe_11s_seg_pf.onnx --names /work/export11s/yoloe_11s_seg_pf.names --cal-images train --sample-count 32 --output-dir pf-x5
```

X5 使用 opset 11 以及 0 到 255 的 RGB float32 校准数据。S100、S100P、S600 上的 E26、E11 和 v8 均使用 opset 17 图和 0 到 1 的 NPY 数据。E26 统一使用 114 补边。加 `--compile` 后在目标平台对应的 OE 环境中编译，制品仍需单独验证。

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
