[English](README.md) | 简体中文

# 示例输入

<a id="overview"></a>
## 输入

使用可解码的 JPEG 或 PNG，可下载下方 MediaPipe 示例图或自备图像。 以下命令从仓库根目录执行。在主机按[转换指南](../conversion/README_cn.md)导出并编译两个模型，按下列路径转存到板卡。以 X5 为例，在板端执行。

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
