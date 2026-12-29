[English](README.md) | 简体中文

# MODNet

<a id="overview"></a>
## 算法与来源

MODNet 是单阶段人像抠图网络，无需 trimap 即可从一张图片预测 alpha matte。本示例还支持将人像合成到指定背景上。

参考：[ZHKKKe/MODNet](https://github.com/ZHKKKe/MODNet), [Is a Green Screen Really Necessary for Real-Time Portrait Matting?](https://arxiv.org/abs/2011.11961).

<a id="directory"></a>
## 目录结构

```text
modnet/
├── conversion/  # 导出与量化配置
├── evaluator/  # 评估程序与指标
├── model/  # 模型文件与下载脚本
├── runtime/  # 推理程序
├── test_data/  # 示例输入
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="support-matrix"></a>
## 支持的模型

| 目标板卡 | variant | Python | C++ | 状态 |
|---|---|---|---|---|
| X5 | `modnet_512x512_rgb.bin` | supported | not-supported | 制品需手工准备，见[模型准备](model/README_cn.md) |
| X5 | `modnet_photographic_portrait_512x512_rgb_bayese_20261102.bin` | supported | not-supported | 公开摄影人像模型，见[模型准备](model/README_cn.md) |
| S100 / S100P / S600 | `photographic-portrait-512-s-o1-20261103` | supported | not-supported | 已发布 S 系列 HBM 规格，见[模型准备](model/README_cn.md) |

本示例仅提供 Python 推理实现。

公开摄影人像模型拥有独立的[转换说明](conversion/README_cn.md)与显式资产 ID，同时保留原有 X5 手工模型作为默认选择。

<a id="prerequisites"></a>
## 环境前提

板端运行需要所选 RDK X5/S100/S100P/S600 对应的 `hbm_runtime`、NumPy 和 OpenCV。历史默认仍需精确准备外部模型 `x5:modnet:modnet_512x512_rgb.bin`；active 清单没有 URL，且 `sha256: null (unknown)`。模型契约为 float32 RGB NCHW `(1,3,512,512)` 输入和 float32 `(1,1,512,512)` matte 输出。

<a id="quickstart"></a>
## 快速体验

将外部模型放到 `samples/vision/modnet/model/modnet_512x512_rgb.bin`，然后在仓库根目录运行：

```bash
python3 -m samples.vision.modnet.runtime.python.main --target x5 \
  --asset-id x5:modnet:modnet_512x512_rgb.bin
```

命令读取 `test_data/person.jpg`，写出 `test_data/matte.png`；当 `test_data/bg.jpg` 存在时同时写出 `test_data/result.png`。成功判断为退出码 `0` 且 JSON 列出输出路径。该 manual 制品没有可用下载器；`model/download.py` 对旧手工模型打印准备要求并返回 `2`；显式选择已发布摄影人像制品时通过清单下载。

<a id="expected-results"></a>
## 预期结果

matte 是与原图高宽相同的 8-bit 灰度 PNG；可选合成图是保持原图几何的 BGR PNG。具体 alpha 值和质量取决于外部模型；源性能记录见下方评估文档。

<a id="entry-points"></a>
## 入口索引

- [`model/README_cn.md`](./model/README_cn.md)：模型身份、下载命令与校验值。
- [`runtime/python/README_cn.md`](./runtime/python/README_cn.md)：CLI 与 `MODNetMatting` API。
- [`conversion/README_cn.md`](./conversion/README_cn.md)：模型导出与量化配方。
- [`evaluator/README_cn.md`](./evaluator/README_cn.md)：matte 对照步骤与基准性能数据。

<a id="historical-performance"></a>
## 性能数据

RDK X5 的延迟与吞吐参考表及测试条件见 [`evaluator/README_cn.md`](./evaluator/README_cn.md#environment)。

<a id="license"></a>
## 许可

本示例脚本和仓库文件遵循 Apache-2.0。MODNet 源许可声明、论文和上游工程仍归其作者所有。外部 manual 模型没有随源提供模型许可或发布者 checksum。
