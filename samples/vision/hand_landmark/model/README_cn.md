[English](README.md) | 简体中文

# 本地模型组合

<a id="artifacts"></a>
## 制品

四组制品均须自行编译，路径相对于 `$O`。暂无 OSS 模型或板端基准数据。

| 目标 | OE / march | 手掌 | 关键点 | 运行时 |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="directory"></a>
## 目录结构

本目录的两份说明文档列出外部制品。

<a id="preparation"></a>
## 准备步骤

以下命令从仓库根目录执行。在主机按[转换指南](../conversion/README_cn.md)导出并编译两个模型，按下列路径转存到板卡。以 X5 为例，在板端执行。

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
## 伴随文件

无需标签文件。请保留导出清单以便追溯。

<a id="local-paths"></a>
## 本地路径

通过 `--palm-model` 和 `--landmark-model` 显式提供路径，使用 `--skip-palm` 时可省略检测模型。

<a id="formats-checksums"></a>
## 校验值

本地 BIN/HBM 无发布校验值。传输前记录两个哈希，在板端复核。 `sha256: null (unknown)`

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
cd "$O/x5"
sha256sum palm/palm.bin landmark/landmark.bin > SHA256SUMS
sha256sum -c SHA256SUMS
```
