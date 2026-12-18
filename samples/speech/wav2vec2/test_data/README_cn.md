[English](README.md) | 简体中文

# Wav2Vec2 Base 960h 测试音频

`test_audio.wav` 是 22,050 Hz、16 位单声道 PCM 录音（23,385 个采样点）。加载器会重采样至 16 kHz。[reference.json](reference.json) 将文件名映射到参考文本 `THE TRAIN IS COMING`。

按[模型说明](../model/README_cn.md)准备文件后，从 X5 的本目录执行下方命令，结果写入 `result.txt`。

```bash
python3 ../runtime/python/main.py --target x5
```
