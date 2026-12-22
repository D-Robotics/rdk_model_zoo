# 手部关键点本地验收

本目录的候选清单固定到 Sample 本地提交。合入上游前保留在 `candidates/`。公开制品与校验值可在 Sample 发布清单核对。正式精度字段留空，三张 MediaPipe 回归图中包含旋转版本，不能代表独立数据集。

在隔离的 Web 仓库副本中进入 `model_zoo_web/`。以下命令使用已有的 Sample 仓库路径 `SAMPLE_REPO` 和外部证据目录 `O`。副本应放在沙箱内，构建只需 Node 22、Python 3 和 PyYAML。生成器不联网下载权重。

```bash
set -eu
git fetch --no-tags "$SAMPLE_REPO" feat/hand-landmark
export MODEL_ZOO_SAMPLE_REF=7a97c1780b0cfa131ff0007d662e255e5e41c12e
test ! -e data/vision/hand_landmark
cp -r candidates/vision/hand_landmark data/vision/
npm run build:catalog
node scripts/generate-preview.mjs --review-pending hand_landmark/mediapipe_hands/hand-landmark
python3 scripts/hand_landmark_preview.py --receipts "$O/web" --boards "$O/boards" \
  --image "$O/hand.jpg" --output "$O/web/index.html" --review-dir dist-pending-review
```

在浏览器中打开 `dist-pending-review/index.html#model/hand-landmark-mediapipe-hands-hand-landmark-x5-model`。仅查看交互页时，省略 `--review-dir`，直接打开输出的 HTML。此页展示预先计算的 C++ 结果，无实时推理。中英文、并发条件、目标板及叠加显示均可切换。

`--receipts` 目录下的 `readback.json` 记录匿名回读的 URL、字节数和 SHA-256，`staged/assets/rdk_<target>/hand_landmark/pair_*/v1/board.json` 是对应的板测记录。每块板的 `run1/cpp-full/hands.json` 和原图按记录的摘要核验。仅在本地生成带预测结果的封面，发布前需审核图片授权。公开下载仅使用原始模型和配套文件，预览不改变发布状态。
