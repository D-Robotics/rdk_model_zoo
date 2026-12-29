English | [简体中文](README_cn.md)

# Example input

<a id="overview"></a>
## Input

Supply a JPEG or PNG that OpenCV can decode. For a full frame, include the wrist and fingertips. For `--skip-palm`, use an upright crop of one hand.

The example photo comes from [MediaPipe](https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg).

From the repository root on X5, [download both models](../model/README.md) and the photo. The downloader verifies the photo and saves it as `$O/hand.jpg`.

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

To use a [local build](../conversion/README.md), skip the download and replace both model paths and `--image`. Check `landmarks` for 21 XYZ triples per accepted hand.
