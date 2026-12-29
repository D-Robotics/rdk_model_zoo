[English](README.md) | 简体中文

# 本地模型组合

<a id="artifacts"></a>
## 制品

手掌检测和关键点模型须对应同一款板卡。下表列出 OSS 下载和[本地编译](../conversion/README_cn.md)后的路径，均相对于 `$O`。

各模型组合的实测延迟和 OE 报告见[板端性能表](../evaluator/README_cn.md#reference-results)。

| 目标 | OE / march | 手掌 | 关键点 | 运行时 |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="directory"></a>
## 目录结构

`download.sh` 封装了 `download.py`，用于读取发布清单并下载校验模型。添加 `--with-image` 可同时获取示例照片。

<a id="preparation"></a>
## 准备步骤

在已安装 PyYAML 的 X5 板端，从仓库根目录执行。下载器校验 SHA-256 并保留已有文件。校验失败时请换用空目录重新下载。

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

<a id="accompanying-files"></a>
## 伴随文件

`hand.jpg` 是可选样图。左右手标签由模型结果直接生成，无需标签文件。自行导出时请保留 `manifest.json`。

<a id="local-paths"></a>
## 本地路径

通过 `--palm-model` 和 `--landmark-model` 显式指定文件。输入已摆正的单手裁剪图时，用 `--skip-palm` 代替检测模型路径。

仅下载模型时，在仓库根目录按板卡选用以下命令。

```bash
O="$HOME/hand_landmark_outputs"
python3 samples/vision/hand_landmark/model/download.py --target x5 --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s100 --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s100p --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s600 --output-dir "$O"
```

<a id="formats-checksums"></a>
## 校验值

下载器按 `<target>/<stage>/<stage>.{bin,hbm}` 保存模型。

下表 8 组校验值来自 [X5 清单](../../../../docs/release/x5/models.yaml)和 [S 系列清单](../../../../docs/release/s/models.yaml)。

| 目标 | 清单制品名 | SHA-256 |
| --- | --- | --- |
| x5 | `mediapipe_palm_x5.bin` | `6aa49bbb30b68afabc384ea7c817fdec72d51687d5808cf4f009d48159a1d9ee` |
| x5 | `mediapipe_landmark_x5.bin` | `94a3256166c9ea9a141f77266e8b54fc7153ba2b8eb4ae8dacccb1002a639fa7` |
| s100 | `s100/mediapipe_palm_s100.hbm` | `ca5f6b994f068b4d16c8e00ccbe4c8bc8b34266c5033ca7416e68c0dff7322fb` |
| s100 | `s100/mediapipe_landmark_s100.hbm` | `bdf4fab6a7d37a77f0b90527ddad9d78fad8344600ccfe2c911390253a065856` |
| s100p | `s100p/mediapipe_palm_s100p.hbm` | `f79a37f40241333b4698841cbc5e9a3d0f38e5975b3ea1d4f4f34f7e1dd84cc7` |
| s100p | `s100p/mediapipe_landmark_s100p.hbm` | `0af17e1ae0f4157bb011bee2ee195077eb67d33efbf79202332a33210b1e8ea0` |
| s600 | `s600/mediapipe_palm_s600.hbm` | `815ee3eaeb6dd0b13d0d5d77b588247317303e3f897138e45e6e458817bd11c8` |
| s600 | `s600/mediapipe_landmark_s600.hbm` | `5f2578289b5394d2f10b035153e75ff6c32c52b4f4b67ffc1869a9074f547698` |

下载后可记录本地校验值，传输文件后再用 `sha256sum -c` 复核。

```bash
O="$HOME/hand_landmark_outputs"
cd "$O/x5"
sha256sum palm/palm.bin landmark/landmark.bin > SHA256SUMS
sha256sum -c SHA256SUMS
```
