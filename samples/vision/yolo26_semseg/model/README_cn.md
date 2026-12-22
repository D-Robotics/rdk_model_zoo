[English](README.md) | 简体中文

# YOLO26 SemSeg · 制品

<a id="artifacts"></a>
## 手动准备制品

采用 manual 手动安装。尚无公开下载地址或已验证摘要。 `sha256: null (unknown)`

| Target | march | Variant | Python / C++ | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | manual | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | manual | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | manual | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | manual | nashp · .hbm |

发布清单只登记手动准备入口，制品列表为空。请用 `bash download.sh --list-models` 查看 20 个候选文件的本地路径。

<a id="directory"></a>
## 目录结构

download.py 检查路径，download.sh 与 download_model.sh 转发相同参数。

<a id="preparation"></a>
## 显式准备

在本目录执行。从 /data 复制对应制品。最后一条命令只检查文件是否存在。

```bash
bash download.sh --list-models
bash download_model.sh --target x5 --variant n --dry-run
mkdir -p x5
cp /data/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin x5/
bash download_model.sh --target x5 --variant n
```

<a id="accompanying-files"></a>
## 附属文件

无需额外标签文件，ID 顺序与导出通道一致。

<a id="local-paths"></a>
## 本地路径与外部副本

`model/<target>/yolo26{n,s,m,l,x}-sem-ade20k.bpu_{bayese,nashe,nashm,nashp}_640x640_nv12.{bin,hbm}`

可用 --model-path 指定本地制品。

<a id="formats-checksums"></a>
## 格式与摘要

采用 manual 手动安装。尚无公开下载地址或已验证摘要。 `sha256: null (unknown)`运行前与自己的转换记录核对摘要。

```bash
sha256sum x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin
```
