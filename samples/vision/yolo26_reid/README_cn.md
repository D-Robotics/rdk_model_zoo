[English](README.md) | 简体中文

# YOLO26 ReID（行人重识别）

<a id="overview"></a>
## 算法与来源

**行人重识别（Person Re-Identification, ReID）** 用于在跨摄像头、不同视角或不同时刻的画面中，判断多张行人图像是否属于同一目标，常接在行人检测器之后，应用于多目标跟踪、跨镜检索与机器人行人跟随等场景。

YOLO26 ReID 基于 [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) 主干网络构建，将单张行人裁剪图映射为 512 维 L2 归一化外观特征向量；两个向量的点积即为余弦相似度，数值越接近 1 表示外观越相似。

- **多档规模**：提供 `n / s / m / l / x` 五档尺寸，覆盖低延迟实时部署到高精度检索。
- **两组权重**：`MSMT17` 训练版（`n` 默认）侧重跨场景通用泛化，`Market-1501` 微调版（`n-market` 等）在该数据集场景下精度更高。
- **平台与语言**：覆盖 RDK X5 / S100 / S100P / S600 全系列 BPU 推理，提供 Python 与 C++ 双语言实现。

<a id="directory"></a>
## 目录结构

```text
yolo26_reid/
├── model/            # 模型下载与 SHA-256 校验
├── runtime/
│   ├── python/       # Python 接口与命令行
│   └── cpp/          # C++ 推理与测速
├── conversion/       # ONNX 导出与量化配置
├── evaluator/        # Market-1501 检索评测与板端性能
├── test_data/        # 行人样图
└── tests/            # Python 与 C++ 主机测试
```

<a id="support-matrix"></a>
## 支持矩阵

四款板卡均支持上述 10 个变体。推理前，程序将行人裁剪图直接拉伸到 448×448 像素。

| 板卡 | march | 模型 | NV12 输入 | 语言 |
| --- | --- | --- | --- | --- |
| `x5` | bayes-e | `bayese` · `.bin` | 单张量 | Python / C++ |
| `s100` | nash-e | `nashe` · `.hbm` | Y / UV | Python / C++ |
| `s100p` | nash-m | `nashm` · `.hbm` | Y / UV | Python / C++ |
| `s600` | nash-p | `nashp` · `.hbm` | Y / UV | Python / C++ |

<a id="prerequisites"></a>
## 环境前提

- 使用对应板卡的系统镜像，X5 建议使用 RDK OS 3.5.0 或更高版本。单个模型占用约 3.1–36.3 MB 磁盘空间。
- **Python** 3.10+、NumPy、OpenCV 4.x 和板端 `hbm_runtime`。
- **C++** CMake 3.16+、C++17、OpenCV 4.x 和板端 DNN SDK，S 系列还需要 UCP。

<a id="quickstart"></a>
## 快速体验

在 RDK X5 的仓库根目录执行以下两条命令，下载模型并处理[行人样图](test_data/person.jpg)。

```bash
bash samples/vision/yolo26_reid/model/download_model.sh --target x5 --variant n
bash samples/vision/yolo26_reid/runtime/python/run.sh --target x5 --variant n
```

切换板卡或权重时，两条命令都要修改。例如，在 S100 上运行微调版可用 `--target s100 --variant n-market`。

<a id="expected-results"></a>
## 预期结果

程序先打印板卡和模型路径，再输出含 512 个浮点数的 JSON 数组。成功时退出码为 0，数组保存到 `result/embedding.json`。再次运行时，用 `--output` 指定新目录或加 `--no-save` 只看终端输出。

两组权重在四款板卡上的 [Market-1501 检索精度与板端吞吐（FPS）](evaluator/README_cn.md#reference-results) 见评测说明。

<a id="entry-points"></a>
## 入口索引

- [模型准备](model/README_cn.md) · 选择文件并校验 SHA-256。
- [Python 推理](runtime/python/README_cn.md) · 用 `Yolo26ReID.predict()` 提取特征。
- [C++ 推理](runtime/cpp/README_cn.md) · 编译和运行板端程序。
- [模型转换](conversion/README_cn.md) · 导出 ONNX、准备校准数据并编译。
- [评测](evaluator/README_cn.md) · 计算检索精度、比对双语言结果并测速。
- [示例输入](test_data/README_cn.md) · 替换行人裁剪图。

<a id="license"></a>
## 许可说明

示例代码遵循仓库的 [Apache-2.0 许可](../../../LICENSE)。Ultralytics 许可见[上游 AGPL-3.0 声明](conversion/UPSTREAM_NOTICE.md)，权重和数据集按各自的授权条款使用。
