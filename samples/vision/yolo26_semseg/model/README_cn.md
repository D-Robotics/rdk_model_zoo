[English](README.md) | 简体中文

# YOLO26 SemSeg · 制品

<a id="artifacts"></a>
## 已发布制品

下载脚本从公网 OSS 获取模型，并校验字节数和 SHA-256。

| 板卡 | 目标架构 | 变体 | 获取方式 | 制品格式 |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | 下载 | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | 下载 | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | 下载 | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | 下载 | nashp · .hbm |

请用 `bash download.sh --list-models` 查看全部 20 个已发布下载链接、SHA-256 摘要与本地路径，也可加 `--target x5` 只列出单板。

<a id="directory"></a>
## 目录结构

```text
model/
├── artifacts.py            # 读取下载地址、文件大小和 SHA-256 校验值
├── download.py             # 下载并校验选定的模型
├── download.sh             # 启动下载程序
├── download_model.sh       # 接受与 download.sh 相同的参数
└── <target>/               # 存放下载到本地的对应板卡模型
```

下载程序使用 PyYAML 读取 `docs/release/{x5,s}/models.yaml` 中的模型清单。

<a id="preparation"></a>
## 下载模型

在本目录执行。前两条命令显示发布信息。最后一条命令下载模型或校验已有文件，校验失败时保留原文件。

```bash
bash download.sh --list-models
bash download_model.sh --target x5 --variant n --dry-run
bash download_model.sh --target x5 --variant n
```

<a id="accompanying-files"></a>
## 附属文件

无需额外标签文件，ID 顺序与导出通道一致。

<a id="local-paths"></a>
## 本地路径与外部副本

`model/<target>/yolo26{n,s,m,l,x}-sem-ade20k.bpu_{bayese,nashe,nashm,nashp}_640x640_nv12.{bin,hbm}`

用 `--model-path` 指定本地模型文件。

<a id="formats-checksums"></a>
## 格式与摘要

下载脚本会按公网 OSS 发布清单校验字节数与 SHA-256。可将下方命令输出与 `--dry-run` 摘要比对。

```bash
sha256sum x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin
```
