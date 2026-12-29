[English](README.md) | 简体中文

# RepVGG 模型制品

<a id="artifacts"></a>
## 模型清单

分类推理只需一个模型文件。按板卡和规格从 [X5 发布清单](../../../../docs/release/x5/models.yaml)或 [S 系列发布清单](../../../../docs/release/s/models.yaml)下载对应文件。

| `--target` | `--variant` | 相对 `model/` 的路径 |
| --- | --- | --- |
| `x5` | `a0` | `RepVGG_A0_224x224_nv12.bin` |
| `x5` | `a1` | `RepVGG_A1_224x224_nv12.bin` |
| `x5` | `a2` | `RepVGG_A2_224x224_nv12.bin` |
| `x5` | `b0` | `RepVGG_B0_224x224_nv12.bin` |
| `x5` | `b1g2` | `RepVGG_B1g2_224x224_nv12.bin` |
| `x5` | `b1g4` | `RepVGG_B1g4_224x224_nv12.bin` |
| `x5` | `timm-a0-rvgg-in1k` | `repvgg_a0_rvgg_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-a1-rvgg-in1k` | `repvgg_a1_rvgg_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-a2-rvgg-in1k` | `repvgg_a2_rvgg_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b0-rvgg-in1k` | `repvgg_b0_rvgg_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b1g4-rvgg-in1k` | `repvgg_b1g4_rvgg_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-a0-rvgg-in1k-s-int16-o1-20261103` | `s100/repvgg_a0_rvgg_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-a1-rvgg-in1k-s-int16-o1-20261103` | `s100/repvgg_a1_rvgg_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-a2-rvgg-in1k-s-int16-o1-20261103` | `s100/repvgg_a2_rvgg_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b0-rvgg-in1k-s-int16-o1-20261103` | `s100/repvgg_b0_rvgg_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b1g4-rvgg-in1k-s-int16-o1-20261103` | `s100/repvgg_b1g4_rvgg_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-a0-rvgg-in1k-s-int16-o1-20261103` | `s100p/repvgg_a0_rvgg_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-a1-rvgg-in1k-s-int16-o1-20261103` | `s100p/repvgg_a1_rvgg_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-a2-rvgg-in1k-s-int16-o1-20261103` | `s100p/repvgg_a2_rvgg_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b0-rvgg-in1k-s-int16-o1-20261103` | `s100p/repvgg_b0_rvgg_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b1g4-rvgg-in1k-s-int16-o1-20261103` | `s100p/repvgg_b1g4_rvgg_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-a0-rvgg-in1k-s-int16-o1-20261103` | `s600/repvgg_a0_rvgg_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-a1-rvgg-in1k-s-int16-o1-20261103` | `s600/repvgg_a1_rvgg_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-a2-rvgg-in1k-s-int16-o1-20261103` | `s600/repvgg_a2_rvgg_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b0-rvgg-in1k-s-int16-o1-20261103` | `s600/repvgg_b0_rvgg_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b1g4-rvgg-in1k-s-int16-o1-20261103` | `s600/repvgg_b1g4_rvgg_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

在仓库根目录执行下列命令之一，下载所需模型。X5 的默认规格为 `a0`。

```bash
bash samples/vision/repvgg/model/download.sh x5 a0
python3 samples/vision/repvgg/model/download.py --target x5 --variant timm-a0-rvgg-in1k
python3 samples/vision/repvgg/model/download.py --target s100 --variant timm-a0-rvgg-in1k-s-int16-o1-20261103
```

下载器先写临时文件。若服务器提供文件长度、发布方提供 SHA-256，下载器会核对相应信息。已存在的文件会保留，成功时打印目标路径和实测摘要。

板卡离线时可先在主机下载，再按上表的相对路径复制到板端。若校验失败，核对规格并移走不匹配的文件后重试。

<a id="accompanying-files"></a>
## 配套文件

命令行默认读取 [`gooze.JPEG`](../test_data/gooze.JPEG)。[`imagenet_classes.names`](../../../../datasets/imagenet/imagenet_classes.names) 按类别索引排列，每行一个 ImageNet 类别名。

<a id="local-paths"></a>
## 本地路径

X5 文件保存在 `samples/vision/repvgg/model/`，S 系列文件放在其下的 `s100/`、`s100p/` 或 `s600/` 子目录。可在仓库根目录运行下列命令查看路径，无需板端 SDK。

```bash
python3 samples/vision/repvgg/runtime/python/main.py --target x5 --variant timm-a0-rvgg-in1k --dry-run
python3 samples/vision/repvgg/runtime/python/main.py --target s100 --variant timm-a0-rvgg-in1k-s-int16-o1-20261103 --dry-run
```

指定 `--model-path` 时，同时传入 [`--list-models`](../runtime/python/README_cn.md#usage) 列出的完整 `--asset-id`，例如 `x5:repvgg:RepVGG_A0_224x224_nv12.bin`。

<a id="formats-checksums"></a>
## 格式与校验值

X5 的 `.bin` 使用打包 NV12，S 系列的 `.hbm` 分别接收 Y 和 UV 平面。输入尺寸均为 224×224，输出为 1,000 个 float32 分类分数（logits）。

X5 清单中 `a0`, `a1`, `a2`, `b0`, `b1g2`, `b1g4` 的校验值为 `sha256: null (unknown)`。`timm-` 规格可用下表的发布方摘要核对下载文件。

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `timm-a0-rvgg-in1k` | `3f3111c92486c05616a2b394dfeca1eb2f700e7f132267c1ef61a86961e8ba8e` |
| `x5` | `timm-a1-rvgg-in1k` | `d41ee89774b405f99ab7eaee6ffb8f1652c27c5c09da6256ca10fe6b7c81e9d8` |
| `x5` | `timm-a2-rvgg-in1k` | `bc5995b374a5d1ba5ebbde6cddf63f37be69c2334ba29a8a28fe3733a1058fa5` |
| `x5` | `timm-b0-rvgg-in1k` | `dff1ebcb268f9a9293340b0919f0347dd368cd8a5973c0025c06dc509435c577` |
| `x5` | `timm-b1g4-rvgg-in1k` | `fecec65d7a920c1842e92e547f3628a6607c5d0467d5b57c562acdd0092c1f99` |
| `s100` | `timm-a0-rvgg-in1k-s-int16-o1-20261103` | `dc6e53bdb9a5c05adc31093e4e4aea5a51a506fcf50da9d757827e89e1e371f3` |
| `s100` | `timm-a1-rvgg-in1k-s-int16-o1-20261103` | `2df40e3a8d28babb207ec73cbafc4c1e0c37117bbdd3f59376764201a03d9be9` |
| `s100` | `timm-a2-rvgg-in1k-s-int16-o1-20261103` | `859001bfe57e631d713a22bc28189dc3809b7201bee88974e051659030020f3c` |
| `s100` | `timm-b0-rvgg-in1k-s-int16-o1-20261103` | `58f46632c845559fd6cc547bb2144ad50c9a948bb2fe736b0197d75477a26988` |
| `s100` | `timm-b1g4-rvgg-in1k-s-int16-o1-20261103` | `1a7ec10170aec3f9ce765c8ce7aa0396911b1356882c350a327824b2323f0328` |
| `s100p` | `timm-a0-rvgg-in1k-s-int16-o1-20261103` | `eed172fca2dff8e6b5269178dd98e1cc1c89071bdaac9e658c3f7adf0f3669d4` |
| `s100p` | `timm-a1-rvgg-in1k-s-int16-o1-20261103` | `51d3a0154300c0231bfc79880bcb4782e0b23aea37cbc91018bbdb34af832aba` |
| `s100p` | `timm-a2-rvgg-in1k-s-int16-o1-20261103` | `893b31ad008ccaea505da7cd12d43b409388cf377efe396158116345d2464dea` |
| `s100p` | `timm-b0-rvgg-in1k-s-int16-o1-20261103` | `375eba30ff4e7161a5a2050524e7a8350dfca2f1ecb2d38a39b1e10a42c8ad17` |
| `s100p` | `timm-b1g4-rvgg-in1k-s-int16-o1-20261103` | `ddf75da850a5e1216789f6973e2d79d88fc446cc0efce6ae1358e1f9d9464639` |
| `s600` | `timm-a0-rvgg-in1k-s-int16-o1-20261103` | `b9afa71d1e474ecfd6e64c8be99f0fbe8f94deecba0440a263d2b9991a32959d` |
| `s600` | `timm-a1-rvgg-in1k-s-int16-o1-20261103` | `7c06a7ecf64b88ea50f897c65416b65ef4e9754a7c962a3d9f2818f114a0d238` |
| `s600` | `timm-a2-rvgg-in1k-s-int16-o1-20261103` | `816b1cfc07aab3b3ee8acce3f020f041f234c24b58cc724df67e2c61f242b5d9` |
| `s600` | `timm-b0-rvgg-in1k-s-int16-o1-20261103` | `77e370b203c2ff0f8ae1ca43294b99babb5c6d17098d3e5224ce8590654e7c97` |
| `s600` | `timm-b1g4-rvgg-in1k-s-int16-o1-20261103` | `1e84808d07ae02e0ae6d9017eb353d71dbcb4d02a16c810b8e441c2b562ef671` |
