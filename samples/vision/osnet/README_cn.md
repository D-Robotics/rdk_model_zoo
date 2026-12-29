[English](README.md) | 简体中文

# OSNet 行人重识别

<a id="overview"></a>
## 算法与来源

行人重识别（ReID）用一张行人裁剪图在其他摄像头的图库中查找相似行人。跟踪系统也可以借助外观特征，在行人被遮挡后重新关联轨迹。

OSNet 通过通道门控融合不同尺度的外观信息。本示例使用 Market1501 训练的 x1.0 权重，每张裁剪图生成一个 512 维向量。将归一化向量做点积即可按相似度排序。

[deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid) · [ICCV](https://arxiv.org/abs/1905.00953) · [官方权重](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html)

<a id="directory"></a>
## 目录

```text
osnet/
├── model/          # 制品准备与身份记录
├── runtime/        # Python 特征提取与 C++ 验证
├── conversion/     # 导出、校准及编译配置
├── evaluator/      # Market1501 评测与参考结果
├── test_data/      # 私有准备的固定输入
├── tests/          # 主机行为测试
└── third_party/    # 固定上游源码与 MIT 许可证
```

<a id="support-matrix"></a>
## 支持矩阵

| 板卡 | 版本 | 运行语言 | 模型来源 |
| --- | --- | --- | --- |
| x5 | spatial-rgb-late8 （默认） | Python / C++ | Archive BIN |
| x5 | spatial-rgb-int16, spatial-rgb | Python / C++ | X5 私有包 |
| s100 | s100-f32-int16 | Python / C++ | Archive HBM (nash-e) |
| s100p | s100p-f32-int16 | Python / C++ | Archive HBM (nash-m) |
| s600 | s600-f32-int16 | Python / C++ | Archive HBM (nash-p) |

<a id="prerequisites"></a>
## 环境前提

- X5 使用 libdnn 1.24.5 和 HBRT 3.15.55.0。可选的 X5 TAR、BIN 和固定输入约需 40 MB。
- S100/S100P 使用 OS 4.0.5-Beta，S600 使用 OS 5.1.0。两者均需 UCP/DNN 3.13.6 和 HBRT 4.7.5。
- Python ≥3.10、NumPy、Pillow ≥9.1（S100 也可用 9.0.1）和板端提供的 `hbm_runtime`。
- 原生测速需 C++17、CMake ≥3.16 和对应板端 SDK。

<a id="quickstart"></a>
## 快速体验

在 X5 仓库根目录运行，将图片路径换成有权使用的行人裁剪图。下载脚本校验 SHA-256，下载内容仅含模型。

```bash
python3 samples/vision/osnet/model/download.py --target x5 --download
python3 samples/vision/osnet/runtime/python/main.py --target x5 \
  --variant spatial-rgb-late8 --test-img /absolute/path/person_crop.jpg --output feature.npy
```

S 系列请同时替换板卡和版本。以下命令适用于 S100。

```bash
python3 samples/vision/osnet/model/download.py --target s100 --download
python3 samples/vision/osnet/runtime/python/main.py --target s100 \
  --variant s100-f32-int16 --test-img /absolute/path/person_crop.jpg --output feature.npy
```

<a id="expected-results"></a>
## 预期结果

退出码为 0 时，`feature.npy` 保存形状为 `(512,)` 的 float32 向量。默认 L2 范数约为 1，使用 `--raw` 可保留原始特征。

```bash
python3 -c 'import numpy as np; f=np.load("feature.npy"); print(f.shape, f.dtype, np.linalg.norm(f))'
```

各版本的 Market1501 精度和板端性能见[参考结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口索引

- [模型准备](model/README_cn.md) — 下载模型并核对校验值
- [Python](runtime/python/README_cn.md) — 提取特征并集成模型接口
- [C++](runtime/cpp/README_cn.md) — 编译原生程序并测速
- [模型转换](conversion/README_cn.md) — 导出、校准与编译
- [评测](evaluator/README_cn.md) — 测量检索精度与延迟

<a id="license"></a>
## 许可说明

示例代码遵循 [Apache-2.0](../../../LICENSE)。上游 OSNet 代码须保留 [MIT 声明](third_party/LICENSE.deep-person-reid)。[权重](https://github.com/KaiyangZhou/deep-person-reid/issues/520)及转换模型仅供研究。

Market1501 禁止再分发及商用，请自行准备有权使用的图片或私有固定输入。详见[许可说明](third_party/LICENSE_REVIEW.md)。
