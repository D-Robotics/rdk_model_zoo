[English](README.md) | 简体中文

# RTMPose 示例输入

<a id="overview"></a>
## 图像与目标框

仓库自带的 [bus.jpg](../../../../datasets/coco/assets/bus.jpg) 解码为 uint8 BGR 图像。示例框 `48,390,245,905` 选中左侧人物，坐标按原图像素 `x1,y1,x2,y2` 排列。

在仓库根目录使用[本地编译的 X5 模型](../model/README_cn.md#preparation)运行。S 系列请用 `model/download.py` 下载匹配的 HBM，并替换 `--target` 和 `MODEL`。

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```

检查 JSON 中的 17 个关键点，并在 `$D/results/pose.png` 中查看左侧人物上的黄色标记。
