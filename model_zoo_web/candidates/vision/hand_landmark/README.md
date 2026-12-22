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
node scripts/generate-preview.mjs --review-pending hand_landmark/mediapipe_hands/hand-landmark "$O"
```

打开 `dist-pending-review/index.html#model/hand-landmark-mediapipe-hands-hand-landmark-x5-model-palm`。页面复用全站目录、详情、下载弹窗和中英文切换。Palm 192 与 Landmark 224 分别对应各自的文件、单图 Runtime 和 OE 报告。端到端与回归精度来自同一对模型。开发资源中的运行及转换说明来自固定的 Sample 提交，模型仓库指向上游 MediaPipe。

`$O/web/readback.json` 记录匿名回读的 URL、字节数和 SHA-256。`$O/web/staged/assets/rdk_<target>/hand_landmark/pair_*/v1/board.json` 是对应的板测记录。生成器按记录核验 `$O/boards/<target>/run1/cpp-full/hands.json` 和 `$O/hand.jpg`，封面仅供本地验收。正式构建不包含候选模型。发布前需完成图片授权审核和独立数据集评测。
