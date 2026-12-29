[English](README.md) | 简体中文

# EfficientFormerV2 模型制品

<a id="artifacts"></a>
## 模型清单

每行对应一个可下载的单阶段分类模型。下载脚本从 [X5 清单](../../../../docs/release/x5/models.yaml)和 [S 系列清单](../../../../docs/release/s/models.yaml)读取文件名和下载地址。

| `--target` | `--variant` | 相对 `model/` 的路径 |
| --- | --- | --- |
| `x5` | `s0` | `EfficientFormerv2_s0_224x224_nv12.bin` |
| `x5` | `s1` | `EfficientFormerv2_s1_224x224_nv12.bin` |
| `x5` | `s2` | `EfficientFormerv2_s2_224x224_nv12.bin` |
| `x5` | `timm-s0-snap-dist-in1k` | `efficientformerv2_s0_snap_dist_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s1-snap-dist-in1k` | `efficientformerv2_s1_snap_dist_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s2-snap-dist-in1k` | `efficientformerv2_s2_snap_dist_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | `s100/efficientformerv2_s0_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | `s100/efficientformerv2_s1_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | `s100/efficientformerv2_s2_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | `s100p/efficientformerv2_s0_snap_dist_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | `s100p/efficientformerv2_s1_snap_dist_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | `s100p/efficientformerv2_s2_snap_dist_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | `s600/efficientformerv2_s0_snap_dist_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | `s600/efficientformerv2_s1_snap_dist_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | `s600/efficientformerv2_s2_snap_dist_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

<a id="directory"></a>
## 目录结构

```text
model/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── __init__.py  # Python 脚本
├── download.py  # 准备模型文件
└── download.sh  # 模型准备命令
```

<a id="preparation"></a>
## 准备步骤

X5 默认使用 `s0`。在 S 系列板卡上，请用 `--variant` 指定对应版本。

从仓库根目录选择一条命令下载模型。使用 Shell 脚本时，第一个参数是板卡，第二个参数是模型版本。

```bash
bash samples/vision/efficientformerv2/model/download.sh x5 s0
bash samples/vision/efficientformerv2/model/download.sh x5 s2
python3 samples/vision/efficientformerv2/model/download.py --target x5 --variant timm-s0-snap-dist-in1k
python3 samples/vision/efficientformerv2/model/download.py --target s100 --variant timm-s0-snap-dist-in1k-s-int16-o1-20261103
python3 samples/vision/efficientformerv2/model/download.py --target s100p --variant timm-s0-snap-dist-in1k-s-int16-o1-20261103
python3 samples/vision/efficientformerv2/model/download.py --target s600 --variant timm-s2-snap-dist-in1k-s-int16-o1-20261103
```

下载脚本先检查文件长度和清单中已有的 SHA-256，成功后保存文件、打印计算出的摘要并以 0 退出。若已有文件校验失败，请先移走该文件再重试。

<a id="accompanying-files"></a>
## 随伴文件

分类运行还需要每行一个类别的 ImageNet 标签文件：
`datasets/imagenet/imagenet_classes.names`。该文件已检入仓库，无需下载。

<a id="local-paths"></a>
## 本地路径

[Python 运行时](../runtime/python/README_cn.md#usage)默认从 `model/` 读取 X5 文件，从 `model/s100/`、`model/s100p/` 或 `model/s600/` 读取 S 系列文件。

自定义 `--model-path` 时，同时传入 `--list-models` 列出的完整 `--asset-id`。以下分别为 X5 和 S100 示例。

- `x5:efficientformerv2:EfficientFormerv2_s0_224x224_nv12.bin`
- `s:efficientformerv2:s100/efficientformerv2_s0_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm`

<a id="formats-checksums"></a>
## 格式与校验值

- X5 的 `.bin` 接收打包的 NV12 数据，S 系列的 `.hbm` 分别接收 Y 和 UV 张量。两者均输出 1,000 个 float32 分类分数（logits）。
- 下表列出发布清单中的 SHA-256。`null (unknown)` 表示清单未提供校验值。

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `s0` | `null (unknown)` |
| `x5` | `s1` | `null (unknown)` |
| `x5` | `s2` | `null (unknown)` |
| `x5` | `timm-s0-snap-dist-in1k` | `9801c094b4ad082a5adae8d1d626aa0db76265662096fda7adcc4956c4085c4e` |
| `x5` | `timm-s1-snap-dist-in1k` | `57cdfcf0cb3361856d3a61e66db44cba81d04de6d90041ee3334cef6695ee109` |
| `x5` | `timm-s2-snap-dist-in1k` | `a21ded802247f01a73016b9f967b6b356bb677f8db13d3579cfb2d6336057476` |
| `s100` | `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | `b4bb6cbda485686879c17dc8685d1aef4023e2d8fee0ff666ef98b37d7be2cca` |
| `s100` | `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | `28318eedb1f28827184cedf80ef84c0d3f6e13fbee661e34d3bce03973b81dda` |
| `s100` | `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | `7bf35ae42b3f6103d2f005601859e4eff15c004fdfafd5f4d1470eb68f990963` |
| `s100p` | `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | `96d55aa193b5e45df9d1b4613a841a8043d6e6b37195c7e7b6e65e4173d02b8b` |
| `s100p` | `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | `86d348528055e5b6516fab288eae0ade10dd6c98aa28be8f8765075636f4fe23` |
| `s100p` | `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | `18da3568068fb9b995521b51e314a53d86895f5b61a8ed316ed3647a0181facb` |
| `s600` | `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | `f566c597ccc0ffc8cc1393ec73d0db41cea6aba66415d454c2d5da5cfb892ebf` |
| `s600` | `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | `da663fc57e52540e797b93b4c565d0e0169834ac58cb19c6db48abd8c91e7bee` |
| `s600` | `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | `cb6c9513b9fe1339c80d2f7f9ee29b8e4d51bd1d07419b44d2bcd87c24d04fd5` |
