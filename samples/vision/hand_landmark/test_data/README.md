English | [简体中文](README_cn.md)

# Example input

<a id="overview"></a>
## Input

Use a readable JPEG or PNG. Run from the repository root. Download the MediaPipe example image together with the default model pair using `model/download.py --with-image` (see [model guide](../model/README.md)), or export and compile locally via the [conversion guide](../conversion/README.md). For X5, run the following on the board:

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image
test -s "$O/x5/palm/palm.bin" && test -s "$O/x5/landmark/landmark.bin"
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" --output-dir "$O/result"
python3 -m json.tool "$O/result/hands.json"
```
