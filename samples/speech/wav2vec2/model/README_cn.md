[English](README.md) | 简体中文

# Wav2Vec2 Base 960h 模型文件

<a id="artifacts"></a>
## 制品清单

| 制品 | 格式 | 目标 | 阶段 | 来源 |
| --- | --- | --- | --- | --- |
| `wav2vec2_base_960h_1x65535_x5.bin` | `.bin` | `x5` | 波形到 CTC 分数 | 手动编译 |

<a id="directory"></a>
## 目录结构

本目录存放本地推理文件和准备说明。X5 清单登记为手动准备，目前没有官方预编译下载地址。

<a id="preparation"></a>
## 准备步骤

1. 按[转换说明](../conversion/README_cn.md)导出、校准并编译 Wav2Vec2 Base 960h，保留下列文件名。
2. 将部署文件复制到 X5 仓库的 `samples/speech/wav2vec2/model/`。保留仓库中的 `utils/` 等目录。
3. 在主机和板端分别进入本目录执行下方命令。如果两端摘要不一致，请重新复制相关文件，再运行推理。

```bash
sha256sum wav2vec2_base_960h_1x65535_x5.bin vocab.json
```

<a id="accompanying-files"></a>
## 伴随文件

必需的 [vocab.json](vocab.json) 记录 32 个 CTC 符号的编号。未传 `--vocab-path` 时先查找模型同目录词表，再使用仓库附带的文件。默认空白符编号为 0。

<a id="local-paths"></a>
## 本地路径

- `--model-path` → `samples/speech/wav2vec2/model/wav2vec2_base_960h_1x65535_x5.bin`
- `--vocab-path` → `samples/speech/wav2vec2/model/vocab.json`（默认回退位置）

<a id="formats-checksums"></a>
## 格式与校验值

官方校验值待发布（`sha256: null (unknown)`）。下表为 2026-12-16 在 X5 上使用 `sha256sum` 核对的本地文件摘要。校准数据和工具版本变化会影响重新编译的摘要。

| 文件 | 格式 | 本地 SHA-256 |
| --- | --- | --- |
| `wav2vec2_base_960h_1x65535_x5.bin` | `.bin` | `a7f81ce77a3c94488b17ab074df6cd09e3d2ae5b23dc1de25e28cff9db51afbf` |
| `vocab.json` | `.json` | `077ae8cb5e91669233bafb2e28657d4e61a0e42e429a71d7743e8f4381dd47cd` |

该二进制文件摘要与 [LibriSpeech 评测记录](../evaluator/results/librispeech-test-clean-x5/summary.json)一致。
