English | [简体中文](README_cn.md)

# RTMPose example image

<a id="overview"></a>
## Image and boxes

Use the bundled [bus.jpg](../../../../datasets/coco/assets/bus.jpg) as BGR uint8. This directory documents the first person box. From repository root with the X5 body graph run the following.

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```
