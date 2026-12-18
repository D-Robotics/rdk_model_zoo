[English](README.md) | 简体中文

# Whisper Tiny 模型文件

<a id="artifacts"></a>
## 制品清单

| 制品 | 格式 | 目标 | 阶段 | 来源 |
| --- | --- | --- | --- | --- |
| `whisper_encoder_tiny_80x3000_x5.bin` | `.bin` | `x5` | 编码器 | 手动编译 |
| `whisper_decoder_tiny.onnx` | `.onnx` | X5 CPU | 解码器 | 导出 ONNX |

<a id="directory"></a>
## 目录结构

本目录存放本地推理文件和准备说明。X5 清单登记为手动准备，目前没有官方预编译下载地址。

<a id="preparation"></a>
## 准备步骤

1. 按[转换说明](../conversion/README_cn.md)导出、校准并编译 Whisper Tiny，保留下列文件名。
2. 将部署文件复制到 X5 仓库的 `samples/speech/whisper/model/`。保留仓库中的 `utils/` 等目录。
3. 在主机和板端分别进入本目录执行下方命令。如果两端摘要不一致，请重新复制相关文件，再运行推理。

```bash
sha256sum whisper_encoder_tiny_80x3000_x5.bin whisper_decoder_tiny.onnx multilingual.tiktoken
```

<a id="accompanying-files"></a>
## 伴随文件

导出脚本复制必需的 `multilingual.tiktoken`（50,257 条映射）。请使用多语言 Tiny 权重。运行时在初始化时生成一次 80 × 201 的 Mel 滤波器组，可通过 `--mel-filters-path` 指定自定义权重。

<a id="local-paths"></a>
## 本地路径

- `--encoder-model-path` → `samples/speech/whisper/model/whisper_encoder_tiny_80x3000_x5.bin`
- `--decoder-model-path` → `samples/speech/whisper/model/whisper_decoder_tiny.onnx`
- `--vocab-path` → `samples/speech/whisper/model/multilingual.tiktoken`

<a id="formats-checksums"></a>
## 格式与校验值

官方校验值待发布（`sha256: null (unknown)`）。下表为 2026-12-16 在 X5 上使用 `sha256sum` 核对的本地文件摘要。校准数据和工具版本变化会影响重新编译的摘要。

| 文件 | 格式 | 本地 SHA-256 |
| --- | --- | --- |
| `whisper_encoder_tiny_80x3000_x5.bin` | `.bin` | `b2251e4d9838c28a891b121c8967c89ea1de1b9be3030a2833796e08cf34de5e` |
| `whisper_decoder_tiny.onnx` | `.onnx` | `1576d28781b2dbcf64069e8633edf518e9431f0c659264b630d241807dc6d99f` |
| `multilingual.tiktoken` | `.tiktoken` | `b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126` |
