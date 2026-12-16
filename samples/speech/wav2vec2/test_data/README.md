English | [简体中文](README_cn.md)

# Wav2Vec2 Base 960h test audio

`test_audio.wav` is a mono, 16-bit PCM recording at 22,050 Hz (23,385 samples). The loader resamples it to 16 kHz. [reference.json](reference.json) pairs its filename with `THE TRAIN IS COMING`.

Run from this directory on X5 after [preparing the model](../model/README.md). The runtime writes `result.txt`.

```bash
python3 ../runtime/python/main.py --target x5
```
