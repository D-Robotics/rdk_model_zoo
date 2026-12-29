[English](README.md) | 简体中文

# FCOS 目标检测

<!-- public-specification-20261105 -->
本次新增的独立 S100 规格、下载与运行命令见 [公开转换规格](conversion/public-20261105.md)。以下旧规格及测试记录保留原含义。

<a id="overview"></a>
## 算法与来源

FCOS 是单阶段、无 anchor 的检测器，在五个特征层上预测类别分数、左上右下距离和 center-ness。

- 来源：[FCOS 论文](https://arxiv.org/abs/1904.01355)、[官方实现](https://github.com/tianzhi0549/FCOS)
- 本仓位置：`samples/vision/fcos` 的 X5 Python 示例。
- 模型协议：packed NV12 输入、80 类、5 个分类输出、5 个框回归输出和 5 个 center-ness 输出。

<a id="directory"></a>
## 目录结构

```text
fcos/
├── conversion/  # 导出与量化配置
├── evaluator/  # 评估程序与指标
├── model/  # 模型文件与下载脚本
├── runtime/  # 推理程序
├── test_data/  # 示例输入
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── __init__.py  # Python 脚本
└── requirements-host.txt  # 源码或数据文件
```

<a id="support-matrix"></a>
## 支持矩阵

| 变体 | x5 | s100 | s100p | s600 | Python | C++ |
| --- | --- | --- | --- | --- | --- | --- |
| efficientnetb0 / 512 | supported | not-supported | not-supported | not-supported | 是 | 否 |
| efficientnetb2 / 768 | supported | not-supported | not-supported | not-supported | 是 | 否 |
| efficientnetb3 / 896 | supported | not-supported | not-supported | not-supported | 是 | 否 |

板端执行需要镜像提供 `hbm_runtime` 的 X5 板卡。按记录的 X5 检查条件——`test_data/bus.jpg`、direct 缩放、`conf=0.5`、`IoU=0.6`——验证准备好的变体，并用[评估器](evaluator/README_cn.md)对照两套实现；加载时打印的 HBRT 库与模型构建小版本不一致警告不影响结果。

<a id="prerequisites"></a>
## 环境前提

- 板卡：RDK X5；板端镜像提供 `hbm_runtime`。
- 主机检查：Python 3.10+，依赖见 [requirements-host.txt](requirements-host.txt)。
- 推理前必须准备一个清单精确制品；发布记录当前没有 SHA-256。

<a id="quickstart"></a>
## 快速体验

```bash
# cwd：仓库根目录；准备 manifest 中的 B0 制品
bash samples/vision/fcos/model/download.sh --target x5 --variant efficientnetb0
# 预期：samples/vision/fcos/model/fcos_efficientnetb0_detect_512x512_bayese_nv12.bin

# cwd：仓库根目录；仅板端执行；写出标注 JPEG
python3 samples/vision/fcos/runtime/python/main.py \
  --target x5 \
  --asset-id x5:fcos:fcos_efficientnetb0_detect_512x512_bayese_nv12.bin \
  --test-img samples/vision/fcos/test_data/bus.jpg \
  --img-save-path /tmp/fcos-result.jpg
# 成功判断：退出码 0，JSON 含 boxes/scores/class_ids，且 /tmp/fcos-result.jpg 存在。
```

768、896 变体分别使用 `--variant efficientnetb2/efficientnetb3` 与对应精确 asset ID。`--list-models`、`--dry-run --target x5` 不加载 SDK。

<a id="expected-results"></a>
## 预期结果

运行时输出 JSON 字段 `asset_id`、`boxes`、`scores`、`class_ids`、`result_path`。框是原图像素坐标的 float32 `[x1,y1,x2,y2]`，分数为 FCOS confidence，类别 ID 为从 0 开始的 COCO ID。具体值取决于编译制品；已发布的对拍结果见 evaluator README 参考结果。`demo_rdkx5_fcos_detect.jpg` 是参考记录中的示例图。

参考记录给出 B0/B2/B3 BPU 吞吐 323.0/70.9/38.7 FPS、Python 后处理 9/16/20 ms（源测量条件）。

![参考记录 FCOS 演示图](test_data/demo_rdkx5_fcos_detect.jpg)

<a id="performance"></a>
## 性能数据

X5 参考记录（x5-v1.1.3）；完整条件见[评估说明](evaluator/README_cn.md#reference-results)。

| 模型 | 输入尺寸 | BPU 吞吐 | Python 后处理 |
| --- | --- | ---: | ---: |
| FCOS EfficientNet-B0 | 512x512 | 323.0 FPS | 9 ms |
| FCOS EfficientNet-B2 | 768x768 | 70.9 FPS | 16 ms |
| FCOS EfficientNet-B3 | 896x896 | 38.7 FPS | 20 ms |

<a id="entry-points"></a>
## 入口索引

- [model/README_cn.md](model/README_cn.md) — 三个精确 X5 制品与准备步骤。
- [runtime/python/README_cn.md](runtime/python/README_cn.md) — CLI 和三阶段 API（`preprocess`、`infer`、`postprocess`；`predict` 负责串联）。
- [conversion/README_cn.md](conversion/README_cn.md) — 源材料与缺失配方边界。
- [evaluator/README_cn.md](evaluator/README_cn.md) — 板端对照评估器与运行记录格式。

<a id="license"></a>
## 许可

样例代码遵循仓库 Apache-2.0。FCOS 源码和模型权重许可需按官方发布核对；Model Zoo 清单没有单独记录权重许可，也没有记录三个制品的 SHA-256。
