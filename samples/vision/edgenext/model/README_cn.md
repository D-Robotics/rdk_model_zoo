[English](README.md) | 简体中文

# EdgeNeXt 模型制品

<a id="artifacts"></a>
## 模型清单

每行对应一个可下载的单阶段分类模型。下载脚本从 [X5 清单](../../../../docs/release/x5/models.yaml)和 [S 系列清单](../../../../docs/release/s/models.yaml)读取文件名和下载地址。

| `--target` | `--variant` | 相对 `model/` 的路径 |
| --- | --- | --- |
| `x5` | `base` | `EdgeNeXt_base_224x224_nv12.bin` |
| `x5` | `small` | `EdgeNeXt_small_224x224_nv12.bin` |
| `x5` | `x_small` | `EdgeNeXt_x_small_224x224_nv12.bin` |
| `x5` | `xx_small` | `EdgeNeXt_xx_small_224x224_nv12.bin` |
| `x5` | `timm-xx-small-in1k` | `edgenext_xx_small_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-x-small-in1k` | `edgenext_x_small_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-small-usi-in1k` | `edgenext_small_usi_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-base-usi-in1k` | `edgenext_base_usi_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-base-usi-in1k-s-int16-o1-20261103` | `s100/edgenext_base_usi_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-small-usi-in1k-s-int16-o1-20261103` | `s100/edgenext_small_usi_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-x-small-in1k-s-int16-o1-20261103` | `s100/edgenext_x_small_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-xx-small-in1k-s-int16-o1-20261103` | `s100/edgenext_xx_small_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-base-usi-in1k-s-int16-o1-20261103` | `s100p/edgenext_base_usi_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-small-usi-in1k-s-int16-o1-20261103` | `s100p/edgenext_small_usi_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-x-small-in1k-s-int16-o1-20261103` | `s100p/edgenext_x_small_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-xx-small-in1k-s-int16-o1-20261103` | `s100p/edgenext_xx_small_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-base-usi-in1k-s-int16-o1-20261103` | `s600/edgenext_base_usi_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-small-usi-in1k-s-int16-o1-20261103` | `s600/edgenext_small_usi_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-x-small-in1k-s-int16-o1-20261103` | `s600/edgenext_x_small_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-xx-small-in1k-s-int16-o1-20261103` | `s600/edgenext_xx_small_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

X5 默认使用 `base`。在 S 系列板卡上，请用 `--variant` 指定对应版本。

从仓库根目录选择一条命令下载模型。使用 Shell 脚本时，第一个参数是板卡，第二个参数是模型版本。

```bash
bash samples/vision/edgenext/model/download.sh x5 base
bash samples/vision/edgenext/model/download.sh x5 xx_small
python3 samples/vision/edgenext/model/download.py --target x5 --variant timm-xx-small-in1k
python3 samples/vision/edgenext/model/download.py --target s100 --variant timm-base-usi-in1k-s-int16-o1-20261103
python3 samples/vision/edgenext/model/download.py --target s100p --variant timm-base-usi-in1k-s-int16-o1-20261103
python3 samples/vision/edgenext/model/download.py --target s600 --variant timm-xx-small-in1k-s-int16-o1-20261103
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

- `x5:edgenext:EdgeNeXt_base_224x224_nv12.bin`
- `s:edgenext:s100/edgenext_base_usi_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm`

<a id="formats-checksums"></a>
## 格式与校验值

- X5 的 `.bin` 接收打包的 NV12 数据，S 系列的 `.hbm` 分别接收 Y 和 UV 张量。两者均输出 1,000 个 float32 分类分数（logits）。
- 下表列出发布清单中的 SHA-256。`null (unknown)` 表示清单未提供校验值。

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `base` | `null (unknown)` |
| `x5` | `small` | `null (unknown)` |
| `x5` | `x_small` | `null (unknown)` |
| `x5` | `xx_small` | `null (unknown)` |
| `x5` | `timm-xx-small-in1k` | `2508371b8c127d4242a16ba1b5dfd2e8fde6722551a935f3f3809795ad10af24` |
| `x5` | `timm-x-small-in1k` | `228ff7445e626ed52e425ffdd16dbcc2041673eb0f0e2dba716f4eeec7a1ec83` |
| `x5` | `timm-small-usi-in1k` | `cf2c1d997ea9f6124769f965bbf953443f6e82e4c853e88903dd40122bc0bbb6` |
| `x5` | `timm-base-usi-in1k` | `6f720707b4dd6f4c246725c264f1782446b913fd7fe337030e3f54e8651b5f86` |
| `s100` | `timm-base-usi-in1k-s-int16-o1-20261103` | `022e2857a5dfe3bf88c53fac8632c40f372deb0b2fcdacd11084c26e30a422c4` |
| `s100` | `timm-small-usi-in1k-s-int16-o1-20261103` | `e3f4b5b937bc19afeea8f6a385ab2c63de422e418efb01cc37c231f45d0c4b8c` |
| `s100` | `timm-x-small-in1k-s-int16-o1-20261103` | `53136ad963578a5d1830d08ffd1565a6d475885b77944c46f2030b53c6375173` |
| `s100` | `timm-xx-small-in1k-s-int16-o1-20261103` | `ba46e2956d763632178da1f2da819a0849aba09dbb3609c08196cfa296ac0544` |
| `s100p` | `timm-base-usi-in1k-s-int16-o1-20261103` | `13b8fb28940ed462047e5ade28b417eed91601399d2248f035d10cc9c76e8127` |
| `s100p` | `timm-small-usi-in1k-s-int16-o1-20261103` | `2da8963e3491fdeba9f50f6c064770cb22a66b02b24a0f01f8edc2896dc573d3` |
| `s100p` | `timm-x-small-in1k-s-int16-o1-20261103` | `c5f4db10fa7fd3ea45ff3d489102f2c3cf4e32cffbbc894ff69013474e51bb26` |
| `s100p` | `timm-xx-small-in1k-s-int16-o1-20261103` | `c0901bfeef15f24c30ac49397417df88a3130611dea2aa98e7dcb37a6da70f8b` |
| `s600` | `timm-base-usi-in1k-s-int16-o1-20261103` | `e1dc27e65ea7eda7c7d38a89748087bccbb860046675fb0b99ba58c19bceb1b2` |
| `s600` | `timm-small-usi-in1k-s-int16-o1-20261103` | `c8ee3556a6a40f6edf398ecb42a32a7ea0dae35a7ccded4817ab8a1edd0ec129` |
| `s600` | `timm-x-small-in1k-s-int16-o1-20261103` | `cefeb7691017fab4e3fb7532c1430fbfd8bb7336b36e32e0283ae92a72b05bf0` |
| `s600` | `timm-xx-small-in1k-s-int16-o1-20261103` | `f6f7a67ffd08bf6801b9f1845b09820fa39ab2828f5a47bbb5dfb8dd9b176cd3` |
