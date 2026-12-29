[English](README.md) | 简体中文

# Paraformer 语音识别

<a id="overview"></a>
## 概览

Paraformer-large 将 16 kHz 普通话语音转成文本，适合识别短指令或单句录音。编码器提取语音上下文，预测器为每帧分配权重。CPU 上的连续积分触发算法（CIF）将这些权重转换成词元嵌入，供解码器并行识别。

- **支持平台**为 RDK S100，使用三个 HBM 模型和包含 8,404 项的有序词表。
- **输入**为单条语音，长录音请先分段。
- **运行方式**包括直接读取 WAV 的 Python 入口和读取 Python 预处理特征的原生 C++ 入口。
- **模型来源**见 [FunASR](https://github.com/modelscope/FunASR) 和 [S 系列转换配方](conversion/README_cn.md)。

解码器保留重复词元，去除特殊词元和 BPE 标记。示例用于离线识别，不包含语音活动检测、标点恢复、时间戳或自定义热词。

<a id="directory"></a>
## 目录结构

```text
paraformer/
├── conversion/  # 导出与量化配置
├── evaluator/  # 评估程序与指标
├── model/  # 模型文件与下载脚本
├── runtime/  # 推理程序
├── test_data/  # 示例输入
├── tests/  # 自动化测试
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="support-matrix"></a>
## 支持矩阵

| 板卡 | 模型 | 编码器 / 预测器 / 解码器 | 运行语言 |
| --- | --- | --- | --- |
| RDK S100 | Paraformer-large | 400×560 / 400×512 / 100×8404 | Python 和[原生 C++](runtime/cpp/README_cn.md#quickstart) |

请配套使用三个 HBM、`tokens.json`、`am.mvn` 和 `paraformer_config.yaml`。[模型指南](model/README_cn.md#preparation) 列出了默认模型包及 Python 可选的 O1 配方。

<a id="prerequisites"></a>
## 前置条件

主机前端使用 Python 3.12、Torch／torchaudio 2.6.0、FunASR 1.3.14、NumPy 1.26.4、
SoundFile 0.14.0、protobuf 4.23.0。按照[运行说明](runtime/python/README_cn.md#environment)
在独立环境显式安装[前端依赖](runtime/python/requirements-frontend.txt)，以下命令中的
`python` 使用该解释器。帮助／列表／dry-run 仅需基本 Python、NumPy、PyYAML，
不需要 Torch、FunASR 或板端 SDK。

实际推理需要 S100、匹配的板载 `hbm_runtime`、三份 HBM 和固定词表。
系统镜像／SDK 版本以所用制品与板卡镜像为准；本 Sample 未声明最低版本要求。
主机前端环境本身不提供该 SDK。使用已发布制品不需要转换工具链。

磁盘需容纳完整模型包与输出。默认每份特征 `.npy` 为 896,128 字节（400×560 float32
及文件头），另需报告空间。前端会先读取整段音频再截断特征，推理同时加载三模型；
板端容量按三模型常驻加特征并载估算。

<a id="quickstart"></a>
## 快速开始

所有命令从仓库根目录执行。先查看模型包与选择结果，预览不下载、不加载 SDK、
不写文件：

```bash
bash samples/speech/paraformer/model/download_model.sh --target s100 --dry-run
python samples/speech/paraformer/runtime/python/main.py --target s100 --dry-run
```

无板环境可以对两条内置 WAV 执行真实前端。CMVN 和音频已在仓库中，
此模式不需要下载 HBM 或词表：

```bash
python samples/speech/paraformer/runtime/python/main.py --preprocess-only --output-dir outputs/paraformer-prepared
```

成功时退出码为 0，`outputs/paraformer-prepared/result.json` 的 status 为 `completed`，
`feats/` 下有两份特征，独立 `prepared-manifest.json` 的 feat_length 为 71、78。
原清单不变。每次使用新输出目录，已有目录会被拒绝。

在 S100 上显式准备六文件模型包，再进行推理：

```bash
bash samples/speech/paraformer/model/download_model.sh --target s100
python samples/speech/paraformer/runtime/python/main.py --target s100 --output-dir outputs/paraformer-inference
```

下载器打印路径与实测摘要，不覆盖已有文件。历史 HBM 没有发布方哈希；新 O1
组合已登记并核对 SHA-256。准备和推理时传入
`--variant large-contextual-8404-int16-cpuptq-o1-20261104-r02` 选择新组合，详见
[模型包](model/README_cn.md#preparation)。推理核对本机板型、声明制品和物理
张量契约，不自动下载。可选 `runtime/python/run.sh` 转发相同参数，接受 `PYTHON`
环境变量指定解释器，不安装依赖。

<a id="expected-results"></a>
## 预期结果与限制

两条内置 WAV 均产生 float32 `[1,400,560]` 特征，有效帧数分别为 71 和 78，其余补零。30 秒录音产生 500 个 LFR 帧时，前端保留前 400 帧并设置 `truncated`。

推理 `result.json` 包含模型／输入摘要、绑定元数据、逐条文本／token ID、计数和
耗时，参考标注单独保存。HBM 推理的期望转写、CER 与模型延迟以板端运行结果为准。
CIF 无 token 时返回空文本并标明跳过 decoder。输出目录创建后失败，在可写时留下
包含部分结果的 `failed.json`；缺输入、不兼容文件和板型不符均报错，不跳过。

S100 的字符错误率（CER）和各阶段延迟见 [AISHELL 参考结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 各入口

- [模型包](model/README_cn.md)：六文件、身份、下载与重跑行为。
- [Python 运行](runtime/python/README_cn.md#usage)：默认／自定义命令、全部参数、结果、
  阶段接口、完整 CPU 示例和失败处理。
- [测试数据](test_data/README_cn.md)：输入来源与参考文本。
- [C++ 运行](runtime/cpp/README_cn.md)：完整原生应用与启动器；板端运行见 C++ 快速开始。
- [模型转换](conversion/README_cn.md)：严格本地权重加载、真实三阶段 FP32 导出、数值检查、真实音频校准及显式 OE 编排命令。
- [评测](evaluator/README_cn.md)：特征准备、FP32/HMCT 命令、CER 定义、失败记录和历史指标。

<a id="license"></a>
## 许可证

Sample 代码遵循仓库 [Apache-2.0 许可证](../../../LICENSE)，FunASR 派生导出编排另遵循其
[MIT 许可](conversion/LICENSE-FunASR)。上游模型和数据遵循各自条款。活动二进制清单没有逐制品许可字段。
