[English](README.md) | 简体中文

# XFeat Python 运行时

<a id="overview"></a>
## 概述

[VerLab XFeat](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) 为 SLAM 与视觉里程计提取稀疏的 64 维描述子。对重叠视图进行互最近邻匹配，用 RANSAC 估计平面单应矩阵。[CVPR 2024 论文](https://arxiv.org/abs/2404.19174)。

<a id="directory"></a>
## 目录

入口为 `main.py` 或 `run.sh`，`cli.py` 处理选项，`preprocessing.py` 编码图像，`matching.py` 提供接口。

<a id="environment"></a>
## 环境

使用带板端专用 `hbm_runtime` 的兼容 RDK OS 镜像，X5 配套 DNN 1.24.5，S 系列配套 DNN/UCP 3.13.6。使用 Python 3.10+、NumPy 1.23+ 和 OpenCV 4.6+。MNN 时间开销随 `--max-kpts` 呈平方增长。

```bash
sudo apt-get install python3-numpy python3-opencv
```

<a id="usage"></a>
## 用法

在仓库根目录使用下载或本地编译的 [S100 模型](../../model/README_cn.md)，直接调用 `XFeat.predict` 与 `match`：

```bash
export D="$HOME/xfeat-work"
MODEL="$D/s100/compiled/xfeat_s100.hbm"
IMG=datasets/coco/assets/bus.jpg
bash samples/vision/xfeat/runtime/python/run.sh --target s100 --model-path "$MODEL" --image0 "$IMG" --image1 "$IMG" --output-dir "$D/pair"
bash samples/vision/xfeat/runtime/python/run.sh --model-path "$MODEL" --image0 "$IMG" --output-dir "$D/single"
```

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | auto、x5、s100、s100p、s600 |
| `--model-path` | path | `null` | 必填，本地 BIN 或 HBM |
| `--image0` | path | `null` | 必填，参考图 |
| `--image1` | path | `null` | 可选，第二视图 |
| `--max-kpts` | int | `1024` | 每图保留点数，1–307200 |
| `--min-cossim` | float | `0.82` | 余弦下限，范围 [-1,1] |
| `--ransac-thresh` | float | `3.0` | 目标图重投影容差，正像素值 |
| `--output-dir` | path | `outputs` | 输出目录 |
| `--no-save` | bool | `false` | 仅打印 |
| `--list-models` | bool | `false` | 列出支持的制品 |
| `--dry-run` | bool | `false` | 检查参数，不执行推理 |

<a id="results"></a>
## 结果

退出码 0 时打印含模型 SHA-256 的 JSON。单图写入 `features.json`，包括原图像素坐标 `keypoints`、可靠性加权 `scores` 和 64 维 `descriptors`。双图写入 `matches.json`，包括 `indices`、`cosines`、`points0`、`points1`、`match_count`、`inliers`、`inlier_count` 和从 image0 到 image1 的 3×3 `homography`。不足四对匹配或拟合失败时矩阵为 null。`matches.png` 中绿色为内点，红色为外点。

<a id="integration-example"></a>
## 集成示例

在仓库根目录使用下载或本地编译的 [S100 模型](../../model/README_cn.md)，直接调用 `XFeat.predict` 与 `match`：

```python
from pathlib import Path
import cv2
from samples.vision.xfeat.runtime.python.matching import XFeat, match

path = Path.home() / "xfeat-work/s100/compiled/xfeat_s100.hbm"
image = cv2.imread("datasets/coco/assets/bus.jpg")
model = XFeat(path, target="s100")
try:
    frame = model.predict(image)
    print(match(frame, frame)["match_count"])
finally:
    model.close()
```

<a id="stage-io"></a>
## 阶段接口

输入 HWC BGR uint8。`preprocess` 缩放至 640×480，对通道均值图做标准化，返回 packed NV12（460800 字节）或 Y [1,480,640,1] 与 UV [1,240,320,2] 及原图宽高。`infer` 复制并按需反量化为 float32 NCHW [1,C,60,80]，feats、keypoints、reliability 的 C 分别为 64、65、1。`postprocess` 对 65 通道做 softmax，丢弃背景通道，展开 8×8 单元，保留概率 ≥0.05 的 3×3 局部极大值。按概率乘双线性采样可靠性降序排列，同分按 y、x 升序。描述子按 (p+0.5)/8−0.5 截断至网格边界后双线性采样并 L2 归一化。坐标直接按宽高比例还原。返回独立 float32 数组 [N,2]、[N] 和 [N,64]。`predict` 串联三阶段。MNN 同分取最小索引。

Python 采用 512×512 分块矩阵乘法，对可能获胜的行列候选按通道顺序重新累加，保持同分处理和阈值判断一致。评测时设置 `OPENBLAS_NUM_THREADS=1`，避免多进程争用。

<a id="troubleshooting"></a>
## 排查

检测失败时核对板型与后缀，按实际 march 选择制品。估计失败时检查纹理和重叠区域。每个工作线程使用独立实例并在 finally 中关闭。
