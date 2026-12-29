English | [简体中文](README_cn.md)

# Local graph pairs

<a id="artifacts"></a>
## Artifacts

Use the same target for Palm and Landmark. The table lists local paths relative to `$O` for the OSS downloads and [local builds](../conversion/README.md).

See the [board benchmarks and OE reports](../evaluator/README.md#reference-results) for these model pairs.

| Target | OE / march | Palm | Landmark | Runtime |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="directory"></a>
## Files

`download.sh` wraps `download.py`, which reads the release manifests and verifies SHA-256 digests. Use `--with-image` to include the example photo.

<a id="preparation"></a>
## Preparation

Run from the repository root on X5 with PyYAML installed. The downloader verifies SHA-256 and preserves existing files. If a checksum differs, choose a fresh output directory.

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image
test -s "$O/x5/palm/palm.bin" && test -s "$O/x5/landmark/landmark.bin"
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" \
  --output-dir "$O/result"
python3 -m json.tool "$O/result/hands.json"
```

<a id="accompanying-files"></a>
## Other files

`hand.jpg` is optional. The model predicts left and right directly, so no label file is needed. Keep `manifest.json` with custom exports.

<a id="local-paths"></a>
## Paths

Pass the two paths as `--palm-model` and `--landmark-model`. For upright crops, use `--skip-palm` in place of the detector path.

To download models only, choose a command below from the repository root.

```bash
O="$HOME/hand_landmark_outputs"
python3 samples/vision/hand_landmark/model/download.py --target x5 --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s100 --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s100p --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s600 --output-dir "$O"
```

<a id="formats-checksums"></a>
## Checksums

The downloader stores each graph as `<target>/<stage>/<stage>.{bin,hbm}`.

The eight hashes below come from the [X5](../../../../docs/release/x5/models.yaml) and [S-series](../../../../docs/release/s/models.yaml) release manifests.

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

After download, record the local hashes to check the pair again after transfer.

```bash
O="$HOME/hand_landmark_outputs"
cd "$O/x5"
sha256sum palm/palm.bin landmark/landmark.bin > SHA256SUMS
sha256sum -c SHA256SUMS
```
