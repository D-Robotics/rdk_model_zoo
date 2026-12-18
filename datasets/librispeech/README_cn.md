[English](README.md) | 简体中文

# LibriSpeech

LibriSpeech 提供英语有声书真人朗读录音及对应文本。Wav2Vec2 的板端评测使用 `test-clean` 测试集，录音为 16 kHz 单声道 FLAC。Vassil Panayotov、Guoguo Chen、Daniel Povey 和 Sanjeev Khudanpur 以 CC BY 4.0 许可发布了该语料。[OpenSLR SLR12](https://www.openslr.org/12/) · [许可证](https://creativecommons.org/licenses/by/4.0/)

## 在板子上下载

压缩包约 331 MiB。在板端执行以下命令，按官方 MD5 校验后解压。[官方校验值](https://www.openslr.org/resources/12/md5sum.txt)

```bash
mkdir -p "$HOME/datasets/openslr-12"
cd "$HOME/datasets/openslr-12"
curl -fL -C - -o test-clean.tar.gz https://www.openslr.org/resources/12/test-clean.tar.gz
printf '%s  %s\n' 32fa31d27d2e1cad72775fee3f4849a9 test-clean.tar.gz | md5sum -c - && tar -xzf test-clean.tar.gz
```

## 解压后的目录结构

评测脚本按原始的说话人和章节目录读取数据。以这条录音为例，评分时采用章节文本中以 `1089-134686-0001` 开头的那一行作为参考。[运行 Wav2Vec2 板端评测](../../samples/speech/wav2vec2/evaluator/README_cn.md)

```text
LibriSpeech/test-clean/1089/134686/
|-- 1089-134686-0001.flac    # 单条语音录音
`-- 1089-134686.trans.txt    # 本章节的录音 ID 和对应参考文本
```
