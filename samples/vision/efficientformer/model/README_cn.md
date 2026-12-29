[English](README.md) | 简体中文

# EfficientFormer 模型制品

<a id="artifacts"></a>
## 模型清单

每行对应一个可下载的单阶段分类模型。下载脚本从 [X5 清单](../../../../docs/release/x5/models.yaml)和 [S 系列清单](../../../../docs/release/s/models.yaml)读取文件名和下载地址。

| `--target` | `--variant` | 相对 `model/` 的路径 |
| --- | --- | --- |
| `x5` | `l1` | `EfficientFormer_l1_224x224_nv12.bin` |
| `x5` | `l3` | `EfficientFormer_l3_224x224_nv12.bin` |
| `x5` | `timm-l1-snap-dist-in1k` | `efficientformer_l1_snap_dist_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-l3-snap-dist-in1k` | `efficientformer_l3_snap_dist_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-l1-snap-dist-in1k-s-int16-o1-20261103` | `s100/efficientformer_l1_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-l3-snap-dist-in1k-s-int16-o1-20261103` | `s100/efficientformer_l3_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-l1-snap-dist-in1k-s-int16-o1-20261103` | `s100p/efficientformer_l1_snap_dist_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-l3-snap-dist-in1k-s-int16-o1-20261103` | `s100p/efficientformer_l3_snap_dist_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-l1-snap-dist-in1k-s-int16-o1-20261103` | `s600/efficientformer_l1_snap_dist_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-l3-snap-dist-in1k-s-int16-o1-20261103` | `s600/efficientformer_l3_snap_dist_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

X5 默认使用 `l3`。在 S 系列板卡上，请用 `--variant` 指定对应版本。

从仓库根目录选择一条命令下载模型。使用 Shell 脚本时，第一个参数是板卡，第二个参数是模型版本。

```bash
bash samples/vision/efficientformer/model/download.sh x5 l1
bash samples/vision/efficientformer/model/download.sh x5 l3
python3 samples/vision/efficientformer/model/download.py --target x5 --variant timm-l1-snap-dist-in1k
python3 samples/vision/efficientformer/model/download.py --target s100 --variant timm-l1-snap-dist-in1k-s-int16-o1-20261103
python3 samples/vision/efficientformer/model/download.py --target s100p --variant timm-l1-snap-dist-in1k-s-int16-o1-20261103
python3 samples/vision/efficientformer/model/download.py --target s600 --variant timm-l3-snap-dist-in1k-s-int16-o1-20261103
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

- `x5:efficientformer:EfficientFormer_l3_224x224_nv12.bin`
- `s:efficientformer:s100/efficientformer_l1_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm`

<a id="formats-checksums"></a>
## 格式与校验值

- X5 的 `.bin` 接收打包的 NV12 数据，S 系列的 `.hbm` 分别接收 Y 和 UV 张量。两者均输出 1,000 个 float32 分类分数（logits）。
- 下表列出发布清单中的 SHA-256。`null (unknown)` 表示清单未提供校验值。

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `l1` | `null (unknown)` |
| `x5` | `l3` | `null (unknown)` |
| `x5` | `timm-l1-snap-dist-in1k` | `eff4f89b4c1006bbbe0ff729a83028674f6638aa1560e0a1068eb1a98a991b46` |
| `x5` | `timm-l3-snap-dist-in1k` | `25c1c077228e4ff5e734b3f55dc11daa5e80930b9d5e0d00030f5a1233ef6268` |
| `s100` | `timm-l1-snap-dist-in1k-s-int16-o1-20261103` | `0abb44ad5bc75ee18dd8549ce51b8cf6b452bd1026f888903088150feb0f4db7` |
| `s100` | `timm-l3-snap-dist-in1k-s-int16-o1-20261103` | `0c573fa3c77c95ea9d56268eee559cb7739808b2362f0ba3d33bb568a3c86b62` |
| `s100p` | `timm-l1-snap-dist-in1k-s-int16-o1-20261103` | `6f921ccd1495e9ad7eef8e3f76cb46197805475ff22047ccf54c432f7a0d6134` |
| `s100p` | `timm-l3-snap-dist-in1k-s-int16-o1-20261103` | `bfff73dc4d7361e354fcd2aeaf4b735126cf68336860519f4076e81449635913` |
| `s600` | `timm-l1-snap-dist-in1k-s-int16-o1-20261103` | `967e2c16b4d41084ff8484a939c7bf27d713a741b125c3bccf11c5b9310eaaf3` |
| `s600` | `timm-l3-snap-dist-in1k-s-int16-o1-20261103` | `215cefaf8b1ee52bb6ee1d2c9ae148ea2bdaa2005335c00ef57f95017ee8bf4a` |
