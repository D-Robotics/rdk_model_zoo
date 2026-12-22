English | [简体中文](README_cn.md)

# Local graph pairs

<a id="artifacts"></a>
## Artifacts

Download the default graph pairs from OSS or compile locally. Paths are relative to `$O`. Calibration used one image and two crops. These builds demonstrate the pipeline. No public full-dataset accuracy claim is made. See the [paired evaluation protocol](../evaluator/README.md) before considering deployment.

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

Two hands, C++ single-stream mean and aggregate two-stream throughput. Each stream warms up for 10 frames then measures 100, excluding decode and drawing.

| RDK | ms | FPS | OE |
|---|---:|---:|---|
| [X5](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/pair_777ae2ac0c75_94a3256166c9/v1/board.json) | 20.53 | 108.03 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/mediapipe_palm_x5_v1_777ae2ac0c75/v1/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/mediapipe_landmark_x5_v1_94a3256166c9/v1/oe_report.html) |
| [S100](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/pair_46e6974a7798_cdc1c09d9d4a/v1/board.json) | 10.12 | 192.68 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/mediapipe_palm_s100_v1_46e6974a7798/v1/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/mediapipe_landmark_s100_v1_cdc1c09d9d4a/v1/oe_report.html) |
| [S100P](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/pair_c3b526057b39_7058c763bd52/v1/board.json) | 8.44 | 223.84 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/mediapipe_palm_s100p_v1_c3b526057b39/v1/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/mediapipe_landmark_s100p_v1_7058c763bd52/v1/oe_report.html) |
| [S600](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/pair_150c8ecb718e_62153dfe8865/v1/board.json) | 5.41 | 340.64 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/mediapipe_palm_s600_v1_150c8ecb718e/v1/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/mediapipe_landmark_s600_v1_62153dfe8865/v1/oe_report.html) |

```bash
python3 samples/vision/hand_landmark/model/download.py --target x5 --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s100 --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s100p --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s600 --output-dir "$O"
```
