[English](README.md) | 简体中文

# YOLO26 SemSeg · 制品

<a id="artifacts"></a>
## 手动准备制品

请将编译产物（可从 Model Zoo Web 下载或按[转换指南](../conversion/README_cn.md)自行编译）放入 `model/<target>/`；本样例仓库发布清单仅登记本地路径校验入口（`sha256: null (unknown)`）。

| Target | march | Variant | 运行时 | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | Python / C++ | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | Python / C++ | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | Python / C++ | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | Python / C++ | nashp · .hbm |

发布清单只登记手动准备入口，制品列表为空。请用 `bash download.sh --list-models` 查看 20 个候选文件的本地路径。

<a id="directory"></a>
## 目录结构

download.py 检查路径，download.sh 与 download_model.sh 转发相同参数。

<a id="preparation"></a>
## 显式准备

在本目录执行，先将对应模型放入 `$ARTIFACT_DIR`。最后一条命令只检查文件是否存在。

```bash
bash download.sh --list-models
bash download_model.sh --target x5 --variant n --dry-run
mkdir -p x5
cp "$ARTIFACT_DIR/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin" x5/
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

本样例本地校验脚本仅检查文件存在性（`sha256: null (unknown)`），运行前请与转换记录或 Model Zoo Web 校验值核对摘要。

```bash
sha256sum x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin
```
