English | [简体中文](README_cn.md)

# RTMPose example image

<a id="overview"></a>
## Image and box

The bundled [bus.jpg](../../../../datasets/coco/assets/bus.jpg) decodes to a uint8 BGR image. The box `48,390,245,905` selects the person on the left. Coordinates are `x1,y1,x2,y2` in source pixels.

From the repository root, use the [locally compiled X5 model](../model/README.md#preparation) below. For S-series boards, download the matching HBM with `model/download.py` and change `--target` and `MODEL`.

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```

Look for 17 keypoints in the JSON output and yellow marks on the selected person in `$D/results/pose.png`.
