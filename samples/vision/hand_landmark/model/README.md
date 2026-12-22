English | [简体中文](README_cn.md)

# Local graph pairs

<a id="artifacts"></a>
## Artifacts

Download the default graph pairs from OSS or compile locally. Paths are relative to `$O`. The v2 pair uses 12 augmented views of one scene for Palm and two crops for Landmark. Use a fresh output directory when upgrading from v1. No public full-dataset accuracy claim is made. See the [paired evaluation protocol](../evaluator/README.md) before considering deployment.

| Target | OE / march | Palm | Landmark | Runtime |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="directory"></a>
## Files

The two README files describe external files.

<a id="preparation"></a>
## Preparation

Run from the repository root on the board. The downloader requires PyYAML, verifies both hashes and preserves existing files. Skip the download for custom builds. Example for X5 follows.

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
mkdir -p "$O"
curl -fSL https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg -o "$O/hand.jpg"
echo "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12  $O/hand.jpg" | sha256sum -c -
python3 samples/vision/hand_landmark/model/download.py --target x5 --output-dir "$O"
test -s "$O/x5/palm/palm.bin" && test -s "$O/x5/landmark/landmark.bin"
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" --output-dir "$O/result"
python3 -m json.tool "$O/result/hands.json"
```

<a id="accompanying-files"></a>
## Other files

No label files are needed. Save the export manifest with your build evidence.

<a id="local-paths"></a>
## Paths

Pass absolute paths with `--palm-model` and `--landmark-model`. For `--skip-palm`, omit the detector.

<a id="formats-checksums"></a>
## Checksums

The release manifests pin both hashes. The links below open original OE reports and board receipts.

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
cd "$O/x5"
sha256sum palm/palm.bin landmark/landmark.bin > SHA256SUMS
sha256sum -c SHA256SUMS
```

Each predecoded frame runs Palm once and Landmark twice. Timings exclude file I/O, drawing and saving. C++ measures 100 frames per stream after 10 warmups. Dual FPS is aggregate throughput. Python measures 50 frames after 5 warmups. Each platform links to 500-frame tests of each graph with one and two threads, environment and regression results.

| RDK | C++ 1× mean / P95 (ms) | 1× FPS | C++ 2× mean / P95 (ms) | 2× FPS | Python mean (ms) | OE |
|---|---:|---:|---:|---:|---:|---|
| [X5](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/pair_6aa49bbb30b6_94a3256166c9/v1/board.json) | 22.88 / 22.99 | 43.68 | 27.19 / 27.42 | 73.45 | 28.70 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/mediapipe_palm_x5_v2_6aa49bbb30b6/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/mediapipe_landmark_x5_v2_94a3256166c9/v2/oe_report.html) |
| [S100](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/pair_ca5f6b994f06_bdf4fab6a7d3/v1/board.json) | 16.03 / 16.38 | 62.36 | 18.45 / 18.84 | 108.30 | 19.79 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/mediapipe_palm_s100_v2_ca5f6b994f06/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/mediapipe_landmark_s100_v2_bdf4fab6a7d3/v2/oe_report.html) |
| [S100P](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/pair_f79a37f40241_0af17e1ae0f4/v1/board.json) | 13.60 / 13.90 | 73.53 | 16.25 / 16.55 | 122.96 | 16.53 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/mediapipe_palm_s100p_v2_f79a37f40241/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/mediapipe_landmark_s100p_v2_0af17e1ae0f4/v2/oe_report.html) |
| [S600](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/pair_815ee3eaeb6d_5f2578289b53/v1/board.json) | 8.30 / 8.53 | 120.51 | 8.74 / 9.19 | 226.92 | 12.75 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/mediapipe_palm_s600_v2_815ee3eaeb6d/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/mediapipe_landmark_s600_v2_5f2578289b53/v2/oe_report.html) |

```bash
python3 samples/vision/hand_landmark/model/download.py --target x5 --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s100 --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s100p --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s600 --output-dir "$O"
```
