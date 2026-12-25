English | [简体中文](README_cn.md)

# Local graph pairs

<a id="artifacts"></a>
## Artifacts

Download the default graph pairs from OSS or compile locally. Paths are relative to `$O`. The model pair uses 12 augmented views of one scene for Palm and two crops for Landmark. Use a fresh output directory when changing models. No public full-dataset accuracy claim is made. See the [paired evaluation protocol](../evaluator/README.md) before considering deployment.

| Target | OE / march | Palm | Landmark | Runtime |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="directory"></a>
## Files

`download.py` fetches verified model pairs from the release manifests (`docs/release/{x5,s}/models.yaml`) and optionally downloads the example image (`--with-image`). The two README files document the artifacts and checksums.

<a id="preparation"></a>
## Preparation

Run from the repository root on the board. The downloader requires PyYAML, verifies both hashes, preserves existing files, and supports `--with-image` to fetch and verify the MediaPipe example photo (`hand.jpg`). Skip the download for custom builds. Example for X5 follows.

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image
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

The release manifests ([`docs/release/x5/models.yaml`](../../../../docs/release/x5/models.yaml) and [`docs/release/s/models.yaml`](../../../../docs/release/s/models.yaml)) pin all eight SHA-256 hashes (`download.py` saves each pair to `<target>/<stage>/<stage>.{bin,hbm}`). The links below open original OE reports and board receipts.

| Target | Manifest artifact | SHA-256 |
| --- | --- | --- |
| x5 | `mediapipe_palm_x5.bin` | `6aa49bbb30b68afabc384ea7c817fdec72d51687d5808cf4f009d48159a1d9ee` |
| x5 | `mediapipe_landmark_x5.bin` | `94a3256166c9ea9a141f77266e8b54fc7153ba2b8eb4ae8dacccb1002a639fa7` |
| s100 | `s100/mediapipe_palm_s100.hbm` | `ca5f6b994f068b4d16c8e00ccbe4c8bc8b34266c5033ca7416e68c0dff7322fb` |
| s100 | `s100/mediapipe_landmark_s100.hbm` | `bdf4fab6a7d37a77f0b90527ddad9d78fad8344600ccfe2c911390253a065856` |
| s100p | `s100p/mediapipe_palm_s100p.hbm` | `f79a37f40241333b4698841cbc5e9a3d0f38e5975b3ea1d4f4f34f7e1dd84cc7` |
| s100p | `s100p/mediapipe_landmark_s100p.hbm` | `0af17e1ae0f4157bb011bee2ee195077eb67d33efbf79202332a33210b1e8ea0` |
| s600 | `s600/mediapipe_palm_s600.hbm` | `815ee3eaeb6dd0b13d0d5d77b588247317303e3f897138e45e6e458817bd11c8` |
| s600 | `s600/mediapipe_landmark_s600.hbm` | `5f2578289b5394d2f10b035153e75ff6c32c52b4f4b67ffc1869a9074f547698` |

```bash
O="$HOME/hand_landmark_outputs"
cd "$O/x5"
sha256sum palm/palm.bin landmark/landmark.bin > SHA256SUMS
sha256sum -c SHA256SUMS
```

Each predecoded frame runs Palm once and Landmark twice. Timings exclude file I/O, drawing and saving. C++ measures 100 frames per stream after 10 warmups. Dual FPS is aggregate throughput. Python measures 50 frames after 5 warmups. Each platform links to 500-frame tests of each graph with one and two threads, environment and regression results.

| RDK | C++ 1× mean / P95 (ms) | 1× FPS | C++ 2× mean / P95 (ms) | 2× FPS | Python mean (ms) | OE |
|---|---:|---:|---:|---:|---:|---|
| [X5](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/pair_6aa49bbb30b6_94a3256166c9/v1/board.json) | 22.88 / 22.99 | 43.68 | 27.19 / 27.42 | 73.45 | 28.70 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/mediapipe_palm_x5/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/mediapipe_landmark_x5/v2/oe_report.html) |
| [S100](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/pair_ca5f6b994f06_bdf4fab6a7d3/v1/board.json) | 16.03 / 16.38 | 62.36 | 18.45 / 18.84 | 108.30 | 19.79 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/mediapipe_palm_s100/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/mediapipe_landmark_s100/v2/oe_report.html) |
| [S100P](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/pair_f79a37f40241_0af17e1ae0f4/v1/board.json) | 13.60 / 13.90 | 73.53 | 16.25 / 16.55 | 122.96 | 16.53 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/mediapipe_palm_s100p/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/mediapipe_landmark_s100p/v2/oe_report.html) |
| [S600](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/pair_815ee3eaeb6d_5f2578289b53/v1/board.json) | 8.30 / 8.53 | 120.51 | 8.74 / 9.19 | 226.92 | 12.75 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/mediapipe_palm_s600/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/mediapipe_landmark_s600/v2/oe_report.html) |

```bash
python3 samples/vision/hand_landmark/model/download.py --target x5 --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s100 --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s100p --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s600 --output-dir "$O"
```
