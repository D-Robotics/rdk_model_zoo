[English](README.md) | 简体中文

# 示例输入

<a id="overview"></a>
## 输入

使用可解码的 JPEG 或 PNG，从仓库根目录执行。可通过 `model/download.py --with-image` 一并下载 MediaPipe 示例图与默认双模型（详见[模型说明](../model/README_cn.md)），或按[转换指南](../conversion/README_cn.md)在本地导出并编译。以 X5 为例，在板端执行：

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image
test -s "$O/x5/palm/palm.bin" && test -s "$O/x5/landmark/landmark.bin"
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" --output-dir "$O/result"
python3 -m json.tool "$O/result/hands.json"
```
