[English](README.md) | 简体中文

# FasterNet 模型制品

<a id="artifacts"></a>
## 模型清单

分类推理只需一个模型文件。按板卡和规格从 [X5 发布清单](../../../../docs/release/x5/models.yaml)或 [S 系列发布清单](../../../../docs/release/s/models.yaml)下载对应文件。

| `--target` | `--variant` | 相对 `model/` 的路径 |
| --- | --- | --- |
| `x5` | `s` | `FasterNet_S_224x224_nv12.bin` |
| `x5` | `t0` | `FasterNet_T0_224x224_nv12.bin` |
| `x5` | `t1` | `FasterNet_T1_224x224_nv12.bin` |
| `x5` | `t2` | `FasterNet_T2_224x224_nv12.bin` |
| `x5` | `timm-t0-in1k` | `fasternet_t0_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-t1-in1k` | `fasternet_t1_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-t2-in1k` | `fasternet_t2_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s-in1k` | `fasternet_s_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-s-in1k-s-int16-o1-20261103` | `s100/fasternet_s_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-t0-in1k-s-int16-o1-20261103` | `s100/fasternet_t0_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-t1-in1k-s-int16-o1-20261103` | `s100/fasternet_t1_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-t2-in1k-s-int16-o1-20261103` | `s100/fasternet_t2_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s-in1k-s-int16-o1-20261103` | `s100p/fasternet_s_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-t0-in1k-s-int16-o1-20261103` | `s100p/fasternet_t0_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-t1-in1k-s-int16-o1-20261103` | `s100p/fasternet_t1_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-t2-in1k-s-int16-o1-20261103` | `s100p/fasternet_t2_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s-in1k-s-int16-o1-20261103` | `s600/fasternet_s_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-t0-in1k-s-int16-o1-20261103` | `s600/fasternet_t0_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-t1-in1k-s-int16-o1-20261103` | `s600/fasternet_t1_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-t2-in1k-s-int16-o1-20261103` | `s600/fasternet_t2_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

在仓库根目录执行下列命令之一，下载所需模型。X5 的默认规格为 `s`。

```bash
bash samples/vision/fasternet/model/download.sh x5 s
python3 samples/vision/fasternet/model/download.py --target x5 --variant timm-t0-in1k
python3 samples/vision/fasternet/model/download.py --target s100 --variant timm-s-in1k-s-int16-o1-20261103
```

下载器先写临时文件。若服务器提供文件长度、发布方提供 SHA-256，下载器会核对相应信息。已存在的文件会保留，成功时打印目标路径和实测摘要。

板卡离线时可先在主机下载，再按上表的相对路径复制到板端。若校验失败，核对规格并移走不匹配的文件后重试。

<a id="accompanying-files"></a>
## 配套文件

命令行默认读取 [`drake.JPEG`](../test_data/drake.JPEG)。[`imagenet_classes.names`](../../../../datasets/imagenet/imagenet_classes.names) 按类别索引排列，每行一个 ImageNet 类别名。

<a id="local-paths"></a>
## 本地路径

X5 文件保存在 `samples/vision/fasternet/model/`，S 系列文件放在其下的 `s100/`、`s100p/` 或 `s600/` 子目录。可在仓库根目录运行下列命令查看路径，无需板端 SDK。

```bash
python3 samples/vision/fasternet/runtime/python/main.py --target x5 --variant timm-t0-in1k --dry-run
python3 samples/vision/fasternet/runtime/python/main.py --target s100 --variant timm-s-in1k-s-int16-o1-20261103 --dry-run
```

指定 `--model-path` 时，同时传入 [`--list-models`](../runtime/python/README_cn.md#usage) 列出的完整 `--asset-id`，例如 `x5:fasternet:FasterNet_S_224x224_nv12.bin`。

<a id="formats-checksums"></a>
## 格式与校验值

X5 的 `.bin` 使用打包 NV12，S 系列的 `.hbm` 分别接收 Y 和 UV 平面。输入尺寸均为 224×224，输出为 1,000 个 float32 分类分数（logits）。

X5 清单中 `s`, `t0`, `t1`, `t2` 的校验值为 `sha256: null (unknown)`。`timm-` 规格可用下表的发布方摘要核对下载文件。

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `timm-t0-in1k` | `6184220a85312ab715e1fb4556f1b53ace7ddce3bfed9beb56a965cfd3fa5fde` |
| `x5` | `timm-t1-in1k` | `a258b14522e97c4b94d067108b46ce71e154e9c732be0ee2da2a6aa42d2f2757` |
| `x5` | `timm-t2-in1k` | `8ef79e32621b475814c7d2d781e6e0e24d09c6f381c2b7efade3a577bb097012` |
| `x5` | `timm-s-in1k` | `d9c176d83bf1a2df7277bbaa7e1202f489041be584137a9b57faa1e27c2fe63e` |
| `s100` | `timm-s-in1k-s-int16-o1-20261103` | `3088c660ddd44b769afd209b7ba8a1cdebe081e6b70b929a10b25c01439b33b8` |
| `s100` | `timm-t0-in1k-s-int16-o1-20261103` | `13f473701fadb5b2163766c499d4c55664d6188a704e6fde5af2971c06cd8f34` |
| `s100` | `timm-t1-in1k-s-int16-o1-20261103` | `9fb2f11f259f7a6effd23ede49e41dc6c7ccd674f95e90a16024010ef1350aa1` |
| `s100` | `timm-t2-in1k-s-int16-o1-20261103` | `87492dc32abe163eb034f07c7b89af2435558b83df30c7a198e1c12b407604e5` |
| `s100p` | `timm-s-in1k-s-int16-o1-20261103` | `0aa92e46f250f6332ac68d7fb97fe17576db70631c9d219043677b75a265b3ad` |
| `s100p` | `timm-t0-in1k-s-int16-o1-20261103` | `5bceb1136dd47b2487f72da34ff0839214e750debe66f5fd19593ad85a91e2ac` |
| `s100p` | `timm-t1-in1k-s-int16-o1-20261103` | `5e934d517d13b9e540adc08f8a69c75ed7a9f0aaca5f6c0b983877fab124baee` |
| `s100p` | `timm-t2-in1k-s-int16-o1-20261103` | `9f2287dbec50ee5de4ffe1e6ef74f370e0e64e3276c625eec2cea9b4a40e2410` |
| `s600` | `timm-s-in1k-s-int16-o1-20261103` | `c198edf52a2a4b64b75d74d804dda07cc02744cb9dfc2427be7cf3a02d0531d0` |
| `s600` | `timm-t0-in1k-s-int16-o1-20261103` | `0a5edae36c991047aadfc3daf80729a349afa4bad2acd979c82ec628a3e76a63` |
| `s600` | `timm-t1-in1k-s-int16-o1-20261103` | `d8a4305fd30064afca44566a9948b4eb8ac23c67b5b08154f20a052f71efcfff` |
| `s600` | `timm-t2-in1k-s-int16-o1-20261103` | `ed1512bb90b8ca2091b61ff77d91e3451f12e2dc182704162bf4500939970db2` |
