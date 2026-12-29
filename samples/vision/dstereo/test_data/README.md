English | [简体中文](README_cn.md)

# Sample stereo inputs

<a id="overview"></a>
## Input files

This directory ships one rectified 1280×720 stereo pair (`left.png`, `right.png`), its camera calibration metadata (`source.json`), and board disparity preview images for X5 (`v2.7`), S100 (`v3.1`), and S600 (`v3.1`).

| File | Description |
| --- | --- |
| `left.png` / `right.png` | Horizontally rectified 1280×720 stereo pair |
| `source.json` | Calibration parameters (`Focal=507.5314`, `B=0.06554 m`) |
| `result_x5_v2_7.png` | Reference disparity visualization on RDK X5 (`v2.7`) |
| `result_s100_v3_1.png` | Reference disparity visualization on RDK S100 (`v3.1`) |
| `result_s600_v3_1.png` | Reference disparity visualization on RDK S600 (`v3.1`) |

For custom stereo cameras, supply horizontally rectified left and right images of matching dimensions via `--left` and `--right`, and pass `--fx` and `--baseline` together when metric depth output is required.
