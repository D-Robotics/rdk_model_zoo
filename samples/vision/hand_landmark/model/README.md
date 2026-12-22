English | [简体中文](README_cn.md)

# Local graph pairs

<a id="artifacts"></a>
## Artifacts

All pairs require local compilation. Use the matching target directory under `$O`. No OSS models or board benchmarks are available.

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

Run from the repository root.On the host, export and compile the pair using the [conversion guide](../conversion/README.md). Copy both files to the board, preserving the paths below. For X5, run the following on the board.

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
mkdir -p "$O"
curl -fSL https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg -o "$O/hand.jpg"
echo "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12  $O/hand.jpg" | sha256sum -c -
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

Local BIN/HBM builds have no release digest. Record both hashes before transfer and verify on the board. `sha256: null (unknown)`

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
cd "$O/x5"
sha256sum palm/palm.bin landmark/landmark.bin > SHA256SUMS
sha256sum -c SHA256SUMS
```
