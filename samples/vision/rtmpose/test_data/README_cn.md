[English](README.md) | 简体中文

# RTMPose 示例输入

<a id="overview"></a>
## 图像与框

使用仓库 [bus.jpg](../../../../datasets/coco/assets/bus.jpg)，解码为 BGR uint8。本目录说明左侧人物框。在仓库根准备好本地编译的 X5 人体模型（或通过 `model/download.py` 下载 S 系列 `.hbm` 并替换 `--target` 与 `MODEL`）后运行：

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```
