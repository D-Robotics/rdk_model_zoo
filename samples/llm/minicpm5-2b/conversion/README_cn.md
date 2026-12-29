[English](README.md) | 简体中文

# 模型转换

<a id="source-model"></a>
## 源模型

源模型为 OpenBMB/MiniCPM5-2B，固定 revision `0e9c66dce9fedde5ba8663bbcdd54b6810bb929a`（Apache-2.0）。保留原始权重/config/tokenizer，外部适配器负责 SDK 接入。下列命令准备量化模型与运行包。所有代码块依次在同一 shell 环境使用，除非另有目录说明。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── legacy/  # OELLM 1.0.0 流程
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── adapter.py  # Python 脚本
├── create_config.py  # Python 脚本
├── download_data.sh  # Shell 脚本
├── main.py  # 命令行入口
├── package_s600.py  # Python 脚本
├── prepare_tokenizer.py  # Python 脚本
└── s600.yaml  # 配置
```

<a id="toolchain-targets"></a>
## 工具链与目标

- 以解压后的 OpenExplorer LLM 2.0.0-beta1 为准，先阅读包内 `docs/01_环境搭建说明.md` 与 `docs/02_SkillShare初始化与使用.md`。
- 软件包根目录必须同时包含 `llm_compression/` 与 `package/`，且具备 `build_env.sh` 及 compiler、march、hbm_infer、profiler、PyTorch plugin 五类 host whl。
- 所有环境命令均在软件包根目录执行，不要将 `llm_compression` 加入 `PYTHONPATH`；已有可用的 Python 3.10 环境可直接复用。

```bash
export OELLM_SDK_ROOT=/path/to/OpenExplorer_LLM
export SAMPLE=/path/to/rdk_model_zoo/samples/llm/minicpm5-2b
export WORK=/data/minicpm5
cd "$OELLM_SDK_ROOT"
ls llm_compression/build_env.sh package/host/*.whl
conda create -n oellm python=3.10 -y
conda activate oellm
python -c 'import sys; assert sys.version_info[:2] == (3,10)'
sha256sum llm_compression/deps_version.conf > /tmp/minicpm5-deps.sha256
bash llm_compression/build_env.sh
sha256sum -c /tmp/minicpm5-deps.sha256
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD:$PWD/llm_compression/lightcompress${PYTHONPATH:+:$PYTHONPATH}"
```

- 环境验收：按包内环境文档第 7 节完成端到端验证（覆盖 torch、plugins、compiler、hbm-infer 与 CUDA 实际运算），不要改动 `deps_version.conf` 中的固定依赖版本。
- Skill 配置：若存在 `.skillshare`，按包内说明安装 CLI（0.20.21），补齐所需的 target 后执行 `skillshare sync` 与 `skillshare status`。
- 主机依赖版本：`torch 2.8.0+cu128`、`horizon-plugin-pytorch 3.3.5+cu128.torch280`、`profiler 3.3.5`、`HBDK4 compiler/march 4.11.7a2.dev202607040356+dcaae33.develop`、`hbm-infer 3.15.3`。
- 资源需求：校准阶段使用 CUDA；编译阶段为 CPU 任务（入口会自动屏蔽 CUDA），中间产物可能达数十 GB，请预留充足磁盘空间。

<a id="export"></a>
## 权重与配置准备

本配方由 SDK 编排图导出，不提供独立 ONNX 导出命令。以下获取固定权重和数据，并生成后续阶段共享配置。

```bash
mkdir -p "$WORK"
python -c "from huggingface_hub import snapshot_download; snapshot_download('openbmb/MiniCPM5-2B', revision='0e9c66dce9fedde5ba8663bbcdd54b6810bb929a', local_dir='$WORK/MiniCPM5-2B')"
DATA_ROOT="$WORK/datasets" bash "$SAMPLE/conversion/download_data.sh"
python "$SAMPLE/conversion/create_config.py" --model-path "$WORK/MiniCPM5-2B"   --data-root "$WORK/datasets" --output-dir "$WORK/output"
```

## 浮点参考评估

```bash
python "$SAMPLE/conversion/main.py" torch_eval --config_path "$WORK/output/s600.yaml"
```

<a id="calibration"></a>
## 校准与假量化评估

```bash
python "$SAMPLE/conversion/main.py" calib --config_path "$WORK/output/s600.yaml"
python "$SAMPLE/conversion/main.py" torch_eval --config_path "$WORK/output/s600.fake-quant.yaml"
```

<a id="compile"></a>
## 编译

```bash
python "$SAMPLE/conversion/main.py" compile --config_path "$WORK/output/s600.yaml"
```

<a id="validation"></a>
## 验证与参考结果

前文已给出浮点和假量化 torch_eval 命令；完整 HBM 评估入口与原始记录见 [evaluator](../evaluator/README_cn.md)。需要分别报告数学一致性、完整性与相对 PPL，不用单段检查替代 140 段全量结果。

<a id="artifacts"></a>
## 部署文件打包

```bash
python "$SAMPLE/conversion/prepare_tokenizer.py" "$WORK/MiniCPM5-2B" "$WORK/tokenizer"
python "$SAMPLE/conversion/package_s600.py"   "$WORK/output/hbm/MiniCPM5-2B_language_chunk_256_cache_4096_w8_nash-p_corenum_4_4.hbm"   "$WORK/tokenizer" "$WORK/deployment"
```

TRAIN 和 TEST 分开下载并固定校验和。TRAIN 仅因SDK按 test-*.parquet 搜索而改名 test-train-source.parquet，内容仍来自TRAIN。校准使用50段256 token，完整评估使用140段2048 token。假量化配置显式加载 calibration/lm_calibration.pth.tar，入口会拒绝缺失checkpoint，不允许回退为浮点评估；未设置评估步数截断。

- 模型适配：适配器校验无 bias 的 Llama 配置，恢复 `RoPE theta=5000000`，并通过官方 chat template 一次完成分词。
- 编译规格：Nash-p 四核、`opt2`、`jobs8`、256-token prefill、4096 KV cache、FP16 embedding，并保留全部 prefill logits。
- 打包校验：`prepare_tokenizer` 固定非 thinking 模式并检查 token 一致性；`package_s600` 将模板写入 HBM 元数据而不改原始权重。重新编译需重新评测后再部署。

继续阅读[板端评估](../evaluator/README_cn.md)。

<a id="known-gaps"></a>
## 补充准备

## S100 / S100P

独立的 SDK 1.0.0 / leap_llm 编译流程见 [OELLM 1.0.0 转换说明](legacy/README_cn.md)。上文 2.0 配置仅用于 S600。

预编译资产按 [model](../model/README_cn.md) 的固定摘要选用。S100/S100P 的完整精度结论为未达到 ≤3% 相对 PPL 目标，不能用 S600 数字代替。公开指标只对应提供的归档；重建制品按本页配方执行并重新评估后再部署。
