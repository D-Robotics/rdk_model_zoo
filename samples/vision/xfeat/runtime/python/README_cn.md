[English](README.md) | 简体中文

# XFeat Python 运行时

<a id="overview"></a>
## 概述

`XFeat.predict` 从一张 BGR 图像中提取稀疏关键点和 64 维描述子。将两帧的结果传给 `match`，即可找到重叠区域的对应点，用于视觉里程计、定位、视觉 SLAM 或图像拼接。

轻量卷积网络在板端实时检测稀疏关键点并生成描述子，CPU 用互最近邻（MNN）筛选匹配对，再用 RANSAC 估计从第一帧到第二帧的平面单应矩阵。

- **平台**　RDK X5、S100、S100P、S600 均提供 Python 和 C++ 接口。
- **来源**　VeRLab [XFeat 仓库](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) · [CVPR 2024 论文](https://arxiv.org/abs/2404.19174)

<a id="directory"></a>
## 目录

入口为 `main.py` 或 `run.sh`，`cli.py` 处理选项，`preprocessing.py` 编码图像，`matching.py` 提供接口。

<a id="environment"></a>
## 环境

- **板端**　使用带 `hbm_runtime` 的 RDK OS 镜像，X5 配套 DNN 1.24.5，S 系列配套 DNN/UCP 3.13.6。
- **依赖**　Python 3.10+、NumPy 1.23+、OpenCV 4.6+。

```bash
sudo apt-get install python3-numpy python3-opencv
```

<a id="usage"></a>
## 用法

在仓库根目录准备[下载或自行编译的 S100 模型](../../model/README_cn.md)。第一条运行命令用同一张图检查匹配，第二条省略 `--image1` 提取单图特征。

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

推理成功时退出码为 0，终端打印含 `model_sha256` 的 JSON。默认将以下文件写入 `--output-dir` 指定的目录，使用 `--no-save` 时仅打印结果。

- **单图**　`features.json` 包含原图像素坐标 `keypoints`、可靠性加权得分 `scores` 和 64 维 `descriptors`。
- **双图**　`matches.json` 用 `indices` 标识两图中的特征索引。`points0` 和 `points1` 给出对应点在各自原图中的坐标，`cosines` 给出描述子余弦相似度。
- **几何验证**　`match_count` 是匹配对数，`inliers` 标记各对是否为内点，`inlier_count` 是内点数。`matches.png` 用绿色画出内点连线，红色画出外点连线。

`homography` 是从第一张图到第二张图的 3×3 单应矩阵。匹配不足 4 对或拟合失败时，矩阵为 `null`，所有匹配对仍保留。

<a id="integration-example"></a>
## 集成示例

在仓库根目录使用下载或本地编译的 [S100 模型](../../model/README_cn.md)，用 `XFeat.predict` 和 `match` 将样图与自身匹配。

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

`predict` 依次调用三个阶段。

1. `preprocess` 将 uint8 BGR 图像 `[H,W,3]` 直接缩放至 640×480，按通道求均值后对灰度图做标准化，并保留原图宽高。

   X5 使用 460800 字节的 packed NV12。S 系列分别传入 Y `[1,480,640,1]` 和 UV `[1,240,320,2]`。

2. `infer` 按需反量化，返回独立的 float32 NCHW 数组 `[1,C,60,80]`。`feats`、`keypoints`、`reliability` 的 C 分别为 64、65、1。

3. `postprocess` 解码后返回独立的 float32 数据，包括关键点 `[N,2]`、得分 `[N]` 和描述子 `[N,64]`。

解码步骤如下。

- 对每个网格的 65 个通道做 softmax，去掉背景通道，将其余 64 个概率展开为 8×8 像素。
- 保留概率 ≥0.05 的 3×3 局部极大值。按概率乘双线性采样的可靠性排序，得分从高到低，同分时按 y、x 升序。
- 将 `(p+0.5)/8−0.5` 限制在网格边界内，双线性采样描述子并做 L2 归一化。按宽高比例分别把 x、y 还原到原图。

MNN 同分时取最小索引。两图点数上限相同时，匹配时间随 `--max-kpts` 呈平方增长。

Python 采用 512×512 分块矩阵乘法，对可能获胜的行列候选按通道顺序重新累加，保持同分处理和阈值判断一致。评测时设置 `OPENBLAS_NUM_THREADS=1`，避免多进程争用。

<a id="troubleshooting"></a>
## 排查

- 板卡识别失败时，核对板型、模型后缀和编译时的 `march`。
- `homography` 为 `null` 时，检查两图是否有纹理丰富的重叠区域。
- 每个工作线程使用独立的模型实例，在 `finally` 中调用 `close()`。
