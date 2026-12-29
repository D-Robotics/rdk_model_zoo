English | [简体中文](README_cn.md)

# Sample input

<a id="overview"></a>
## Input files

This directory ships the bundled OVCOD-D owl sample image (`owl.jpg`), the 87-class label table (`classes.json`), and a reference X5 detection overlay (`inference.jpg`).

| File | Description |
| --- | --- |
| `owl.jpg` | Default camouflaged-object test image (87-class OVCOD-D) |
| `classes.json` | 87 OVCOD-D class names indexed `0..86` |
| `inference.jpg` | Reference SDDF-S detection overlay on RDK X5 |

Pass any OpenCV-readable BGR image via `--image <path>` to test custom scenes.
