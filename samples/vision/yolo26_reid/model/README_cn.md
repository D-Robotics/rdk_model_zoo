[English](README.md) | 简体中文

# YOLO26 ReID · 制品

<a id="artifacts"></a>
## 已发布制品

下载脚本从公网 OSS 获取模型，并校验字节数和 SHA-256。

| Target | march | Variant | 获取方式 | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | 下载 | bayese · .bin |
| s100 | nash-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | 下载 | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | 下载 | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | 下载 | nashp · .hbm |

请用 `bash download.sh --list-models` 查看全部 40 个候选路径，也可传入 `--target x5` 等具体目标板只列出该板的 10 个路径。10 个变体包括五个 MSMT17 训练的 `yolo26{n,s,m,l,x}-reid` 模型和五个 Market-1501 微调的 `yolo26{n,s,m,l,x}-reid-market` 模型。

<a id="directory"></a>
## 目录结构

`artifacts.py` 定义全部目标板/变体清单与文件名，`download.py` 下载并校验模型，`download.sh` 与 `download_model.sh` 转发相同参数。

<a id="preparation"></a>
## 显式准备

在本目录执行。前两条命令只显示发布信息。最后一条命令下载模型或校验已有文件，校验失败时保留原文件。

```bash
bash download.sh --list-models
bash download_model.sh --target x5 --variant n --dry-run
bash download_model.sh --target x5 --variant n
```

使用 Market-1501 变体时改为 `--variant n-market`，脚本会自动解析对应文件（例如 `yolo26n-reid-market.bpu_bayese_448x448_nv12.bin`）。使用 S100、S100P 或 S600 时将 `--target x5` 替换为 `s100`、`s100p` 或 `s600`。

<a id="accompanying-files"></a>
## 附属文件

无需额外标签文件。每个模型输出一个 512 维特征；身份匹配与检索使用评测指南中的 Market-1501 协议，不使用检测阈值或 NMS 配置文件。

<a id="local-paths"></a>
## 本地路径与外部副本

`model/<target>/yolo26{n,s,m,l,x}-reid.bpu_{bayese,nashe,nashm,nashp}_448x448_nv12.{bin,hbm}`

`model/<target>/yolo26{n,s,m,l,x}-reid-market.bpu_{bayese,nashe,nashm,nashp}_448x448_nv12.{bin,hbm}`

后缀必须与目标板匹配：X5 使用 `bayese`/`.bin`，S100 使用 `nashe`/`.hbm`，S100P 使用 `nashm`/`.hbm`，S600 使用 `nashp`/`.hbm`。可用 `--model-path` 指定本地制品。

<a id="formats-checksums"></a>
## 格式与校验值

下载脚本从公网 OSS 获取模型，并校验字节数和 SHA-256。可将下方命令输出与 `--dry-run` 的摘要比对。

```bash
sha256sum x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin
```

X5 制品为 `.bin`，S100、S100P 和 S600 制品为 `.hbm`。建议在每个本地副本旁记录转换清单与工具链版本。
