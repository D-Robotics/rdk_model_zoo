English | [简体中文](README_cn.md)

# Whisper Tiny test audio

`test_audio.wav` is a mono, 16-bit PCM recording at 22,050 Hz (26,624 samples). The loader resamples it to 16 kHz. [reference.json](reference.json) pairs its filename with `Please open the window.`.

Run from this directory on X5 after [preparing the model](../model/README.md). The runtime writes `result.txt`.

```bash
python3 ../runtime/python/main.py --target x5
```
