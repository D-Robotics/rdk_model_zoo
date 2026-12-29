[English](README.md) | 简体中文

# HGNetV2 模型制品

<a id="artifacts"></a>
## 模型清单

分类推理只需一个模型文件。按板卡和规格从 [X5 发布清单](../../../../docs/release/x5/models.yaml)或 [S 系列发布清单](../../../../docs/release/s/models.yaml)下载对应文件。

| `--target` | `--variant` | 相对 `model/` 的路径 |
| --- | --- | --- |
| `x5` | `b0` | `hgnetv2_b0_224x224_nv12.bin` |
| `x5` | `b1` | `hgnetv2_b1_224x224_nv12.bin` |
| `x5` | `b2` | `hgnetv2_b2_224x224_nv12.bin` |
| `x5` | `b3` | `hgnetv2_b3_224x224_nv12.bin` |
| `x5` | `b4` | `hgnetv2_b4_224x224_nv12.bin` |
| `x5` | `timm-b0-ssld-stage2-ft-in1k` | `hgnetv2_b0_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b1-ssld-stage2-ft-in1k` | `hgnetv2_b1_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b2-ssld-stage2-ft-in1k` | `hgnetv2_b2_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b3-ssld-stage2-ft-in1k` | `hgnetv2_b3_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b4-ssld-stage2-ft-in1k` | `hgnetv2_b4_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100/hgnetv2_b0_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100/hgnetv2_b1_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100/hgnetv2_b2_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100/hgnetv2_b3_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100/hgnetv2_b4_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100p/hgnetv2_b0_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100p/hgnetv2_b1_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100p/hgnetv2_b2_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100p/hgnetv2_b3_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100p/hgnetv2_b4_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s600/hgnetv2_b0_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s600/hgnetv2_b1_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s600/hgnetv2_b2_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s600/hgnetv2_b3_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s600/hgnetv2_b4_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

### X5 文件体积

X5 发布模型表（`rdk_x5 @ e3f9fa3fb5a795b2531bdb84fa60d03768af5956`）
以 MB 列出下列 BIN 文件的近似体积。实际字节数以下载文件为准。

| 变种 | 文件名 | 体积 |
| --- | --- | --- |
| HGNetV2 b0 | `hgnetv2_b0_224x224_nv12.bin` | ~5.9 MB |
| HGNetV2 b1 | `hgnetv2_b1_224x224_nv12.bin` | ~6.2 MB |
| HGNetV2 b2 | `hgnetv2_b2_224x224_nv12.bin` | ~11 MB |
| HGNetV2 b3 | `hgnetv2_b3_224x224_nv12.bin` | ~16 MB |
| HGNetV2 b4 | `hgnetv2_b4_224x224_nv12.bin` | ~19 MB |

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

在仓库根目录执行下列命令之一，下载所需模型。X5 的默认规格为 `b0`。

```bash
bash samples/vision/hgnetv2/model/download.sh x5 b0
python3 samples/vision/hgnetv2/model/download.py --target x5 --variant timm-b0-ssld-stage2-ft-in1k
python3 samples/vision/hgnetv2/model/download.py --target s100 --variant timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103
```

下载器先写临时文件。若服务器提供文件长度、发布方提供 SHA-256，下载器会核对相应信息。已存在的文件会保留，成功时打印目标路径和实测摘要。

板卡离线时可先在主机下载，再按上表的相对路径复制到板端。若校验失败，核对规格并移走不匹配的文件后重试。

<a id="accompanying-files"></a>
## 配套文件

命令行默认读取 [`sandbar.JPEG`](../test_data/sandbar.JPEG)。[`imagenet_classes.names`](../../../../datasets/imagenet/imagenet_classes.names) 按类别索引排列，每行一个 ImageNet 类别名。

<a id="local-paths"></a>
## 本地路径

X5 文件保存在 `samples/vision/hgnetv2/model/`，S 系列文件放在其下的 `s100/`、`s100p/` 或 `s600/` 子目录。可在仓库根目录运行下列命令查看路径，无需板端 SDK。

```bash
python3 samples/vision/hgnetv2/runtime/python/main.py --target x5 --variant timm-b0-ssld-stage2-ft-in1k --dry-run
python3 samples/vision/hgnetv2/runtime/python/main.py --target s100 --variant timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103 --dry-run
```

指定 `--model-path` 时，同时传入 [`--list-models`](../runtime/python/README_cn.md#usage) 列出的完整 `--asset-id`，例如 `x5:hgnetv2:hgnetv2_b0_224x224_nv12.bin`。

<a id="formats-checksums"></a>
## 格式与校验值

X5 的 `.bin` 使用打包 NV12，S 系列的 `.hbm` 分别接收 Y 和 UV 平面。输入尺寸均为 224×224，输出为 1,000 个 float32 分类分数（logits）。

X5 清单中 `b0`, `b1`, `b2`, `b3`, `b4` 的校验值为 `sha256: null (unknown)`。`timm-` 规格可用下表的发布方摘要核对下载文件。

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `timm-b0-ssld-stage2-ft-in1k` | `954668728414f5190755572dd843718c5ec292cb22ff134d67b27fbb98e1cf0b` |
| `x5` | `timm-b1-ssld-stage2-ft-in1k` | `9ab984ea54bbb9d1094791c7bd806c7d658f60d321a32dff5945f1fb1297608a` |
| `x5` | `timm-b2-ssld-stage2-ft-in1k` | `9d16c0d3686c79bdf9031b1ccdde120e37bfb6df6c82e6c6f82a20bdb0f0e9f0` |
| `x5` | `timm-b3-ssld-stage2-ft-in1k` | `30ffaf3fdd73a46f17f4050225d4867e3b730f2902c43dd23f2f3e2037698050` |
| `x5` | `timm-b4-ssld-stage2-ft-in1k` | `c3aef8c8372e6702b29e9c3df4f312bb37d2ab0902c8a59107d06dc1b3675f2c` |
| `s100` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `75713a1ccf28aa432049c4de2e867b8e8eed2a039beedb116f62e5f758b49e35` |
| `s100` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `46069db0d7fff2e464b0ed25914f83823e3770c79da7851cee9f858f242a1f53` |
| `s100` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `142352d3dec60aed263dedb4b92370fe3b97f91a00ad7a6c28dc14c09f6b6624` |
| `s100` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `9138dcb92f088e1c4e7cbc546c53b4fb40c545cd8380e74ad395053f43f56ef8` |
| `s100` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `9a656a39364eabdf1f89805388432e29d51a5978da9d697dd33f7f875d135951` |
| `s100p` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `55de0a6adfdb85cbe286044a182a05411ca4af1de14bb25029426e6abec2120b` |
| `s100p` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `5a4829cf15d6dc97ae78701c14981985afcae4658e8bf73e86eadae711d097ef` |
| `s100p` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `232a4d666887b593603eed2aadcb5693cfaa8269514c71b6efe08717f2852d40` |
| `s100p` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `eb45edc1bce5bdbddbe89a7ad87384a3607acf6f5093ee295746b6fda8221bf6` |
| `s100p` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `ba0c5c5a9d98bb802ae27586d79586a92e638594c8f1bdc85d06451e4c32444d` |
| `s600` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `aa472c3a841ab29bd47031b440a2c002aaaadaad90ce157f41ca87b64540fac7` |
| `s600` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `99ca0abcc0d74740f46cbcd406e8e4dea4ac3ef359c9e2c3e965ef502a701cbb` |
| `s600` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `f4b6816886232874d339aa77d8f3eb42be08d39d1416154369fc7b79759a4387` |
| `s600` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `841b442edd64d5b74f048777a332af9f304207c91e63d9b6043397e2ec9497c5` |
| `s600` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `494860359dbeaeba99bf0f2830a5afa2972ac73c08ad5acc757614e696433ba7` |
