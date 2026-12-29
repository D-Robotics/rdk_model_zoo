[English](README.md) | 简体中文

# ViT 模型

<a id="artifacts"></a>
## 制品

请从[发布清单](../../../../docs/release/s/models.yaml)中选择与数据集对应的 S100 分类模型。路径相对于 `model/`。

| 数据集 | 变体 | HBM 文件 |
| --- | --- | --- |
| CIFAR-10 | `int8` | [`s100/vit_cifar10_batch1_int8.hbm`](https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_s100/ViT/vit_cifar10_batch1_int8.hbm) |
| CIFAR-10 | `int16` | [`s100/vit_cifar10_batch1_int16.hbm`](https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_s100/ViT/vit_cifar10_batch1_int16.hbm) |
| ImageNet-1k | `tv-b16-imagenet1k-224-featuremap-int16-cpuptq-o1-20261105` | `s100/vit_tv_b16_imagenet1k_224_featuremap_int16_cpuptq_o1_20261105_nashe.hbm` |

<a id="directory"></a>
## 目录结构

```text
model/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── converted_featuremap.json  # ViT-B/16 张量与校验值
├── imagenet1k_labels.json  # ImageNet 类别名称
├── download.py  # 准备模型文件
└── download.sh  # 模型准备命令
```

<a id="preparation"></a>
## 准备

在仓库根目录下载任一 CIFAR-10 模型。脚本默认选择 `s100` 和 `int8`，遇到网络或文件错误时返回 2。

```bash
# 在仓库根目录运行
bash samples/vision/vit/model/download.sh s100 int8
python3 samples/vision/vit/model/download.py --target s100 --variant int16
```

如需 ViT-B/16，请在同一目录使用特征图模型下载工具。

```bash
python3 -m utils.py_utils.converted_featuremap --sample vit --target s100 \
  --variant tv-b16-imagenet1k-224-featuremap-int16-cpuptq-o1-20261105 \
  --asset-id s:vit:s100/vit_tv_b16_imagenet1k_224_featuremap_int16_cpuptq_o1_20261105_nashe.hbm
```

离线使用时，将模型复制到上表对应路径，保留来源网址及校验值。

<a id="accompanying-files"></a>
## 伴随文件

`../test_data/cifar10_classes.names` 是整数键 Python 字典字面量，通过 literal_eval 安全解析。十个标签对应 ID 0–9；`airplane_0000.png` 是默认功能图片，推理不下载二者。

`imagenet.py` 从 `imagenet1k_labels.json` 读取 1,000 个类别名称。张量形状和校验值见 [converted_featuremap.json](converted_featuremap.json)。

<a id="local-paths"></a>
## 本地路径

运行时从本目录解析模型，不依赖 cwd。外部 `--model-path` 必须同时提供准确 `--asset-id`，不能只按文件名猜协议。

```bash
python3 samples/vision/vit/runtime/python/main.py --dry-run --target s100 --asset-id s:vit:s100/vit_cifar10_batch1_int16.hbm --model-path /path/to/vit_cifar10_batch1_int16.hbm
```

<a id="formats-checksums"></a>
## 格式与哈希

两个 CIFAR-10 HBM 的清单校验值均为 `sha256: null (unknown)`，请保留下载器打印的本地摘要。特征图模型下载工具按以下 SHA-256 校验 ViT-B/16 HBM。

`441eadef5af415056da40d208b5be88382113c6353f22e9ff22bd96980f7a3e2`
