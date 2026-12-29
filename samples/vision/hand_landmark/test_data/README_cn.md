[English](README.md) | 简体中文

# 示例输入

<a id="overview"></a>
## 输入

使用 OpenCV 可解码的 JPEG 或 PNG 图像。整图尽量保留手腕和指尖。使用 `--skip-palm` 时请传入已摆正的单手裁剪图。

样图来自 [MediaPipe](https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg)。

在 X5 板端仓库根目录[下载双模型](../model/README_cn.md)和样图。下载器校验图片后保存到 `$O/hand.jpg`。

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

使用[自编译模型](../conversion/README_cn.md)时跳过下载，替换模型路径和 `--image`。每只检出的手在 `landmarks` 中有 21 组 XYZ。
