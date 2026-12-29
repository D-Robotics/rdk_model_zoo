[English](README.md) | 简体中文

# EfficientNet 模型制品

<a id="artifacts"></a>
## 模型清单

每行对应一个可下载的单阶段分类模型。下载脚本从 [X5 清单](../../../../docs/release/x5/models.yaml)和 [S 系列清单](../../../../docs/release/s/models.yaml)读取文件名和下载地址。

| `--target` | `--variant` | 相对 `model/` 的路径 |
| --- | --- | --- |
| `x5` | `b2` | `EfficientNet_B2_224x224_nv12.bin` |
| `x5` | `b3` | `EfficientNet_B3_224x224_nv12.bin` |
| `x5` | `b4` | `EfficientNet_B4_224x224_nv12.bin` |
| `x5` | `timm-b2-ra-in1k` | `efficientnet_b2_ra_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b3-ra2-in1k` | `efficientnet_b3_ra2_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b4-ra2-in1k` | `efficientnet_b4_ra2_in1k_bayese_224x224_nv12.bin` |
| `s100` | `lite0` | `s100/efficientnet_lite0_224x224_nv12.hbm` |
| `s100` | `lite1` | `s100/efficientnet_lite1_240x240_nv12.hbm` |
| `s100` | `lite2` | `s100/efficientnet_lite2_260x260_nv12.hbm` |
| `s100` | `lite3` | `s100/efficientnet_lite3_300x300_nv12.hbm` |
| `s100` | `lite4` | `s100/efficientnet_lite4_380x380_nv12.hbm` |
| `s100` | `timm-b2-ra-in1k-s-int16-o1-20261103` | `s100/efficientnet_b2_ra_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b3-ra2-in1k-s-int16-o1-20261103` | `s100/efficientnet_b3_ra2_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b4-ra2-in1k-s-int16-o1-20261103` | `s100/efficientnet_b4_ra2_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b2-ra-in1k-s-int16-o1-20261103` | `s100p/efficientnet_b2_ra_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b3-ra2-in1k-s-int16-o1-20261103` | `s100p/efficientnet_b3_ra2_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b4-ra2-in1k-s-int16-o1-20261103` | `s100p/efficientnet_b4_ra2_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `lite0` | `s600/efficientnet_lite0_224x224_nv12.hbm` |
| `s600` | `lite1` | `s600/efficientnet_lite1_240x240_nv12.hbm` |
| `s600` | `lite2` | `s600/efficientnet_lite2_260x260_nv12.hbm` |
| `s600` | `lite3` | `s600/efficientnet_lite3_300x300_nv12.hbm` |
| `s600` | `lite4` | `s600/efficientnet_lite4_380x380_nv12.hbm` |
| `s600` | `timm-b2-ra-in1k-s-int16-o1-20261103` | `s600/efficientnet_b2_ra_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b3-ra2-in1k-s-int16-o1-20261103` | `s600/efficientnet_b3_ra2_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b4-ra2-in1k-s-int16-o1-20261103` | `s600/efficientnet_b4_ra2_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

X5 默认使用 `b2`，S100 和 S600 默认使用 `lite0`。在 S100P 上，请用 `--variant` 指定对应的 `timm-` 版本。

从仓库根目录选择一条命令下载模型。使用 Shell 脚本时，第一个参数是板卡，第二个参数是模型版本。

```bash
bash samples/vision/efficientnet/model/download.sh x5 b2
bash samples/vision/efficientnet/model/download.sh s100 lite4
bash samples/vision/efficientnet/model/download.sh s600 lite0
python3 samples/vision/efficientnet/model/download.py --target s100 --variant lite1
python3 samples/vision/efficientnet/model/download.py --target x5 --variant timm-b2-ra-in1k
python3 samples/vision/efficientnet/model/download.py --target s100 --variant timm-b2-ra-in1k-s-int16-o1-20261103
python3 samples/vision/efficientnet/model/download.py --target s100p --variant timm-b2-ra-in1k-s-int16-o1-20261103
python3 samples/vision/efficientnet/model/download.py --target s600 --variant timm-b4-ra2-in1k-s-int16-o1-20261103
```

下载脚本先检查文件长度和清单中已有的 SHA-256，成功后保存文件、打印计算出的摘要并以 0 退出。若已有文件校验失败，请先移走该文件再重试。

<a id="accompanying-files"></a>
## 随伴文件

分类运行使用 ImageNet 标签文件
`datasets/imagenet/imagenet_classes.names`（X5 与 S 共用）；运行时
`--label-file` 的默认值即该路径，文件已检入仓库，无需下载。

`test_data/`
内的 `imagenet_classes.names`、`imagenet1000_labels.txt` 与
`imagenet_1k.json` 是 ImageNet-1k 标签的其它格式，需要时经 `--label-file`
显式指定。

<a id="local-paths"></a>
## 本地路径

[Python 运行时](../runtime/python/README_cn.md#usage)默认从 `model/` 读取 X5 文件，从 `model/s100/`、`model/s100p/` 或 `model/s600/` 读取 S 系列文件。

自定义 `--model-path` 时，同时传入 `--list-models` 列出的完整 `--asset-id`。以下分别为 X5 和 S100 示例。

- `x5:efficientnet:EfficientNet_B2_224x224_nv12.bin`
- `s:efficientnet:s100/efficientnet_b2_ra_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm`

<a id="formats-checksums"></a>
## 格式与校验值

- X5 的 `.bin` 接收打包的 NV12 数据，S 系列的 `.hbm` 分别接收 Y 和 UV 张量。两者均输出 1,000 个 float32 分类分数（logits）。
- 下表列出发布清单中的 SHA-256。`null (unknown)` 表示清单未提供校验值。

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `b2` | `null (unknown)` |
| `x5` | `b3` | `null (unknown)` |
| `x5` | `b4` | `null (unknown)` |
| `x5` | `timm-b2-ra-in1k` | `283ad677dfa003e2829e4c38eff83f04d923d68c1637cfcde14018968a8710e7` |
| `x5` | `timm-b3-ra2-in1k` | `fd2e4c54191461f1df4ab32f16dca0f05f7d49fbdcbadd8df0aa1aaf7488f2e7` |
| `x5` | `timm-b4-ra2-in1k` | `3aa041aee0d94b02346413f92ca7c884f1601965cd3f30f4d15fd5b3daf7e8b8` |
| `s100` | `lite0` | `null (unknown)` |
| `s100` | `lite1` | `null (unknown)` |
| `s100` | `lite2` | `null (unknown)` |
| `s100` | `lite3` | `null (unknown)` |
| `s100` | `lite4` | `null (unknown)` |
| `s100` | `timm-b2-ra-in1k-s-int16-o1-20261103` | `e8566edd67924c881f23ea373533623cdce30747a9d8aeaf1838a1b4b45dc4ab` |
| `s100` | `timm-b3-ra2-in1k-s-int16-o1-20261103` | `ab002926a539500682e143ccd56bb103f01ff520b84da65b6768ae5b95115457` |
| `s100` | `timm-b4-ra2-in1k-s-int16-o1-20261103` | `6435fad19dcd6848860c4d25fecf324c2a93714a36a558a7436f2231e577a238` |
| `s100p` | `timm-b2-ra-in1k-s-int16-o1-20261103` | `7c3ddac3de10bd20f693a8bf167e84eff31ba58b33450c169d90f2dda5d8eabc` |
| `s100p` | `timm-b3-ra2-in1k-s-int16-o1-20261103` | `39ebfb44a3f3b72b36cb414753e1b9b9b6fe056f2eca6fda1924e20252657f90` |
| `s100p` | `timm-b4-ra2-in1k-s-int16-o1-20261103` | `e6cf519528014d2b92255fd1ff907334c8bfd60739eea1be47270832e70aaed9` |
| `s600` | `lite0` | `null (unknown)` |
| `s600` | `lite1` | `null (unknown)` |
| `s600` | `lite2` | `null (unknown)` |
| `s600` | `lite3` | `null (unknown)` |
| `s600` | `lite4` | `null (unknown)` |
| `s600` | `timm-b2-ra-in1k-s-int16-o1-20261103` | `6bdf2f916278b3f13ef62e4f6943b52b7db1265b10042ff921541db9b96080a8` |
| `s600` | `timm-b3-ra2-in1k-s-int16-o1-20261103` | `217d3f54a5b8331460717e9eb444375429ff4254ab6f90c121fc93ecbce4b230` |
| `s600` | `timm-b4-ra2-in1k-s-int16-o1-20261103` | `c4aab6454123b8fca151abfe37ad28d3a325eaab8c753f2e3a3a9b28b55a4a61` |
