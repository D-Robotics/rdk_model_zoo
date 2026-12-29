[English](README.md) | 简体中文

# MobileOne 模型制品

<a id="artifacts"></a>
## 模型清单

分类推理只需一个模型文件。按板卡和规格从 [X5 发布清单](../../../../docs/release/x5/models.yaml)或 [S 系列发布清单](../../../../docs/release/s/models.yaml)下载对应文件。

| `--target` | `--variant` | 相对 `model/` 的路径 |
| --- | --- | --- |
| `x5` | `s0` | `MobileOne_S0_224x224_nv12.bin` |
| `x5` | `s1` | `MobileOne_S1_224x224_nv12.bin` |
| `x5` | `s2` | `MobileOne_S2_224x224_nv12.bin` |
| `x5` | `s3` | `MobileOne_S3_224x224_nv12.bin` |
| `x5` | `s4` | `MobileOne_S4_224x224_nv12.bin` |
| `x5` | `timm-s0-apple-in1k` | `mobileone_s0_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s1-apple-in1k` | `mobileone_s1_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s2-apple-in1k` | `mobileone_s2_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s3-apple-in1k` | `mobileone_s3_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s4-apple-in1k` | `mobileone_s4_apple_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-s0-apple-in1k-s-int16-o1-20261103` | `s100/mobileone_s0_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-s1-apple-in1k-s-int16-o1-20261103` | `s100/mobileone_s1_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-s2-apple-in1k-s-int16-o1-20261103` | `s100/mobileone_s2_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-s3-apple-in1k-s-int16-o1-20261103` | `s100/mobileone_s3_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-s4-apple-in1k-s-int16-o1-20261103` | `s100/mobileone_s4_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s0-apple-in1k-s-int16-o1-20261103` | `s100p/mobileone_s0_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s1-apple-in1k-s-int16-o1-20261103` | `s100p/mobileone_s1_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s2-apple-in1k-s-int16-o1-20261103` | `s100p/mobileone_s2_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s3-apple-in1k-s-int16-o1-20261103` | `s100p/mobileone_s3_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s4-apple-in1k-s-int16-o1-20261103` | `s100p/mobileone_s4_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s0-apple-in1k-s-int16-o1-20261103` | `s600/mobileone_s0_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s1-apple-in1k-s-int16-o1-20261103` | `s600/mobileone_s1_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s2-apple-in1k-s-int16-o1-20261103` | `s600/mobileone_s2_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s3-apple-in1k-s-int16-o1-20261103` | `s600/mobileone_s3_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s4-apple-in1k-s-int16-o1-20261103` | `s600/mobileone_s4_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

在仓库根目录执行下列命令之一，下载所需模型。X5 的默认规格为 `s0`。

```bash
bash samples/vision/mobileone/model/download.sh x5 s0
python3 samples/vision/mobileone/model/download.py --target x5 --variant timm-s0-apple-in1k
python3 samples/vision/mobileone/model/download.py --target s100 --variant timm-s0-apple-in1k-s-int16-o1-20261103
```

下载器先写临时文件。若服务器提供文件长度、发布方提供 SHA-256，下载器会核对相应信息。已存在的文件会保留，成功时打印目标路径和实测摘要。

板卡离线时可先在主机下载，再按上表的相对路径复制到板端。若校验失败，核对规格并移走不匹配的文件后重试。

<a id="accompanying-files"></a>
## 配套文件

命令行默认读取 [`tiger_beetle.JPEG`](../test_data/tiger_beetle.JPEG)。[`imagenet_classes.names`](../../../../datasets/imagenet/imagenet_classes.names) 按类别索引排列，每行一个 ImageNet 类别名。

<a id="local-paths"></a>
## 本地路径

X5 文件保存在 `samples/vision/mobileone/model/`，S 系列文件放在其下的 `s100/`、`s100p/` 或 `s600/` 子目录。可在仓库根目录运行下列命令查看路径，无需板端 SDK。

```bash
python3 samples/vision/mobileone/runtime/python/main.py --target x5 --variant timm-s0-apple-in1k --dry-run
python3 samples/vision/mobileone/runtime/python/main.py --target s100 --variant timm-s0-apple-in1k-s-int16-o1-20261103 --dry-run
```

指定 `--model-path` 时，同时传入 [`--list-models`](../runtime/python/README_cn.md#usage) 列出的完整 `--asset-id`，例如 `x5:mobileone:MobileOne_S0_224x224_nv12.bin`。

<a id="formats-checksums"></a>
## 格式与校验值

X5 的 `.bin` 使用打包 NV12，S 系列的 `.hbm` 分别接收 Y 和 UV 平面。输入尺寸均为 224×224，输出为 1,000 个 float32 分类分数（logits）。

X5 清单中 `s0`, `s1`, `s2`, `s3`, `s4` 的校验值为 `sha256: null (unknown)`。`timm-` 规格可用下表的发布方摘要核对下载文件。

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `timm-s0-apple-in1k` | `7e1eff64efcfa8c8e988b14795156481162629cc54bd0dd98bb6e2d786b2a2e2` |
| `x5` | `timm-s1-apple-in1k` | `54029e4f9a504685b63cef09d4e482d93de3914a12b6c17765b7e9b1f2ee8d87` |
| `x5` | `timm-s2-apple-in1k` | `79d92879aade0806677ba5706000a318353246fe929bbbf0c22da9df2805dd83` |
| `x5` | `timm-s3-apple-in1k` | `def6a1ae035182b3b9d094895ca8ed3b179f7c5f1eb097024e6ac03d62916efc` |
| `x5` | `timm-s4-apple-in1k` | `f24c60bd77074f2f550afdc17bc03f0399d73412f15bd5efb7de3a272d7f5faa` |
| `s100` | `timm-s0-apple-in1k-s-int16-o1-20261103` | `c2fb00df63cb38e10e114edead5b0e84d6f9dd1de268b7c914f48856ef365ad5` |
| `s100` | `timm-s1-apple-in1k-s-int16-o1-20261103` | `6984ce821c2e0eb81890ba5b7d7f5f14b51bffd8f9293db576c2e69f921860f1` |
| `s100` | `timm-s2-apple-in1k-s-int16-o1-20261103` | `0ed01ac523b3c895d21ec07c5706f32a512ac33c64556c341ed971fabe9ca354` |
| `s100` | `timm-s3-apple-in1k-s-int16-o1-20261103` | `80823bb0ccdec9ea3157dfbe12f6d4d63ca2c99da558d77b7c6f0a760dc3e6b7` |
| `s100` | `timm-s4-apple-in1k-s-int16-o1-20261103` | `dad029543e4412d9b01464c85060e8f203d7f297a5d7f762189051a5025980d3` |
| `s100p` | `timm-s0-apple-in1k-s-int16-o1-20261103` | `2b000a3e58e986147f6d271943b3311af6fbd36301d88e16741bb7ee4344d01a` |
| `s100p` | `timm-s1-apple-in1k-s-int16-o1-20261103` | `a7013a80f558c39d3abda0deae31957597b21990952fa2798ef4699932408fc7` |
| `s100p` | `timm-s2-apple-in1k-s-int16-o1-20261103` | `afd94d3a3437dbb01a86f62dd206653d5e8b3c005dc986eac109736181a76b7c` |
| `s100p` | `timm-s3-apple-in1k-s-int16-o1-20261103` | `2d1e336dcf32072056f6170150ebc7c8b8e712921d7b38b0059d7814cb63aba1` |
| `s100p` | `timm-s4-apple-in1k-s-int16-o1-20261103` | `8ea2d72abdd68f2741c347b041accdb1ca4edc025de4cadc7d986023962e0c5e` |
| `s600` | `timm-s0-apple-in1k-s-int16-o1-20261103` | `756fceae4f26ef4905041f91986be6ada7197d00140ec04eb29625a3309cad7e` |
| `s600` | `timm-s1-apple-in1k-s-int16-o1-20261103` | `18d438a3617474be8ca91de0038a305374237c593c80ad2c9f960673d2273144` |
| `s600` | `timm-s2-apple-in1k-s-int16-o1-20261103` | `ba79378d83101c97636685f3133920d52094840b1e25c2c98021b0a75f77e70d` |
| `s600` | `timm-s3-apple-in1k-s-int16-o1-20261103` | `87ac08284643ada215f81d85ce292402d5d5346f1397206a784e9e01216bd7ca` |
| `s600` | `timm-s4-apple-in1k-s-int16-o1-20261103` | `6a748685aad95a56bb09978b5555189a55c3fc8bfa3bb96378eca8d54c111776` |
