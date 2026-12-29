[English](README.md) | 简体中文

# FastViT 模型制品

<a id="artifacts"></a>
## 模型清单

分类推理只需一个模型文件。按板卡和规格从 [X5 发布清单](../../../../docs/release/x5/models.yaml)或 [S 系列发布清单](../../../../docs/release/s/models.yaml)下载对应文件。

| `--target` | `--variant` | 相对 `model/` 的路径 |
| --- | --- | --- |
| `x5` | `s12` | `FastViT_S12_224x224_nv12.bin` |
| `x5` | `sa12` | `FastViT_SA12_224x224_nv12.bin` |
| `x5` | `t12` | `FastViT_T12_224x224_nv12.bin` |
| `x5` | `t8` | `FastViT_T8_224x224_nv12.bin` |
| `x5` | `timm-t8-apple-in1k` | `fastvit_t8_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-t12-apple-in1k` | `fastvit_t12_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s12-apple-in1k` | `fastvit_s12_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-sa12-apple-in1k` | `fastvit_sa12_apple_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-s12-apple-in1k-s-int16-o1-20261103` | `s100/fastvit_s12_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-sa12-apple-in1k-s-int16-o1-20261103` | `s100/fastvit_sa12_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-t12-apple-in1k-s-int16-o1-20261103` | `s100/fastvit_t12_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-t8-apple-in1k-s-int16-o1-20261103` | `s100/fastvit_t8_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s12-apple-in1k-s-int16-o1-20261103` | `s100p/fastvit_s12_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-sa12-apple-in1k-s-int16-o1-20261103` | `s100p/fastvit_sa12_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-t12-apple-in1k-s-int16-o1-20261103` | `s100p/fastvit_t12_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-t8-apple-in1k-s-int16-o1-20261103` | `s100p/fastvit_t8_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s12-apple-in1k-s-int16-o1-20261103` | `s600/fastvit_s12_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-sa12-apple-in1k-s-int16-o1-20261103` | `s600/fastvit_sa12_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-t12-apple-in1k-s-int16-o1-20261103` | `s600/fastvit_t12_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-t8-apple-in1k-s-int16-o1-20261103` | `s600/fastvit_t8_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

在仓库根目录执行下列命令之一，下载所需模型。X5 的默认规格为 `s12`。

```bash
bash samples/vision/fastvit/model/download.sh x5 s12
python3 samples/vision/fastvit/model/download.py --target x5 --variant timm-t8-apple-in1k
python3 samples/vision/fastvit/model/download.py --target s100 --variant timm-s12-apple-in1k-s-int16-o1-20261103
```

下载器先写临时文件。若服务器提供文件长度、发布方提供 SHA-256，下载器会核对相应信息。已存在的文件会保留，成功时打印目标路径和实测摘要。

板卡离线时可先在主机下载，再按上表的相对路径复制到板端。若校验失败，核对规格并移走不匹配的文件后重试。

<a id="accompanying-files"></a>
## 配套文件

命令行默认读取 [`bucket.JPEG`](../test_data/bucket.JPEG)。[`imagenet_classes.names`](../../../../datasets/imagenet/imagenet_classes.names) 按类别索引排列，每行一个 ImageNet 类别名。

<a id="local-paths"></a>
## 本地路径

X5 文件保存在 `samples/vision/fastvit/model/`，S 系列文件放在其下的 `s100/`、`s100p/` 或 `s600/` 子目录。可在仓库根目录运行下列命令查看路径，无需板端 SDK。

```bash
python3 samples/vision/fastvit/runtime/python/main.py --target x5 --variant timm-t8-apple-in1k --dry-run
python3 samples/vision/fastvit/runtime/python/main.py --target s100 --variant timm-s12-apple-in1k-s-int16-o1-20261103 --dry-run
```

指定 `--model-path` 时，同时传入 [`--list-models`](../runtime/python/README_cn.md#usage) 列出的完整 `--asset-id`，例如 `x5:fastvit:FastViT_S12_224x224_nv12.bin`。

<a id="formats-checksums"></a>
## 格式与校验值

X5 的 `.bin` 使用打包 NV12，S 系列的 `.hbm` 分别接收 Y 和 UV 平面。输入尺寸均为 224×224，输出为 1,000 个 float32 分类分数（logits）。

X5 清单中 `s12`, `sa12`, `t12`, `t8` 的校验值为 `sha256: null (unknown)`。`timm-` 规格可用下表的发布方摘要核对下载文件。

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `timm-t8-apple-in1k` | `1839db664182916ab72774f159ad12f313a5cac8557b4543bf2cb463741352d8` |
| `x5` | `timm-t12-apple-in1k` | `a2cd5bf97d356c08b1e91ef0ed47beadee65db900f2eadd726f76f3f00c28bb5` |
| `x5` | `timm-s12-apple-in1k` | `208f9a58ff708d2e3e89ff095b27b7abe4c26f22f2b1e958b443109e783a57fa` |
| `x5` | `timm-sa12-apple-in1k` | `86768f530bfcd68e6d0e2a09919f05bbb056fa66fa41a562b8a5fa7a31547760` |
| `s100` | `timm-s12-apple-in1k-s-int16-o1-20261103` | `5bc2edce42485a02977d50c38772b223c082bd07bbc492d79e802d354c4cb846` |
| `s100` | `timm-sa12-apple-in1k-s-int16-o1-20261103` | `d8033c43e19fb0aefe9975feb0ec7934e3d2b31c1dff59e56fb45ac7edddd483` |
| `s100` | `timm-t12-apple-in1k-s-int16-o1-20261103` | `2bddad009e6c5e31b99173cab57b524e9d2678213d7b3ac4378c1397ac80c3e1` |
| `s100` | `timm-t8-apple-in1k-s-int16-o1-20261103` | `a3d79b0ed67efd778b8d1bef33f3dda30b0b9b895729a5c9a02860e4dba0c89f` |
| `s100p` | `timm-s12-apple-in1k-s-int16-o1-20261103` | `45e01b2d17866727ae097ffad70f6465564f823bd2427d3d922730d188123414` |
| `s100p` | `timm-sa12-apple-in1k-s-int16-o1-20261103` | `cc8d6ad252f43385001ef17fb3f959833b3563a5e28c6643c06fc4ab9aaf7fa6` |
| `s100p` | `timm-t12-apple-in1k-s-int16-o1-20261103` | `ca760713a8710805dc26c5cad127aecd05c6dbbb764154c5760550ba170c100a` |
| `s100p` | `timm-t8-apple-in1k-s-int16-o1-20261103` | `db9e83535c004f528fcb144138e814fe3943b8039d58942a046d75beb70d9d65` |
| `s600` | `timm-s12-apple-in1k-s-int16-o1-20261103` | `83196bd13bf22933dfcb51a19a441c0b707e6e2345977d8d51cce5f3a33410c1` |
| `s600` | `timm-sa12-apple-in1k-s-int16-o1-20261103` | `fd1a2a15c67da7867c99794339a8e1bbd43b9feab85610de1fd34b31e177563b` |
| `s600` | `timm-t12-apple-in1k-s-int16-o1-20261103` | `725cf9f7d4b908d81867e37813da16af3c2b2548c08fe971931dec4cfc470cd9` |
| `s600` | `timm-t8-apple-in1k-s-int16-o1-20261103` | `848087549717131ad01eb5b58c0bf3b72ecae8ddd7f240b31c2da912897b8158` |
