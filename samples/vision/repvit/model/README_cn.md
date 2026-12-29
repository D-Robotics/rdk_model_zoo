[English](README.md) | 简体中文

# RepViT 模型制品

<a id="artifacts"></a>
## 制品

按板卡下载分类模型。下表路径均相对于 `model/`。

| 目标板卡 | 变体 | 文件 |
| --- | --- | --- |
| `x5` | `m0_9` | `RepViT_m0_9_224x224_nv12.bin` |
| `x5` | `m1_0` | `RepViT_m1_0_224x224_nv12.bin` |
| `x5` | `m1_1` | `RepViT_m1_1_224x224_nv12.bin` |
| `x5` | `timm-m0-9-dist-450e-in1k` | `repvit_m0_9_dist_450e_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-m1-0-dist-450e-in1k` | `repvit_m1_0_dist_450e_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-m1-1-dist-450e-in1k` | `repvit_m1_1_dist_450e_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-m0-9-dist-450e-in1k-s-int16-o1-20261103` | `s100/repvit_m0_9_dist_450e_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-m0-9-dist-450e-in1k-s-int16-o1-20261103` | `s100p/repvit_m0_9_dist_450e_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-m0-9-dist-450e-in1k-s-int16-o1-20261103` | `s600/repvit_m0_9_dist_450e_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-m1-0-dist-450e-in1k-s-int16-o1-20261103` | `s100/repvit_m1_0_dist_450e_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-m1-0-dist-450e-in1k-s-int16-o1-20261103` | `s100p/repvit_m1_0_dist_450e_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-m1-0-dist-450e-in1k-s-int16-o1-20261103` | `s600/repvit_m1_0_dist_450e_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-m1-1-dist-450e-in1k-s-int16-o1-20261103` | `s100/repvit_m1_1_dist_450e_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-m1-1-dist-450e-in1k-s-int16-o1-20261103` | `s100p/repvit_m1_1_dist_450e_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-m1-1-dist-450e-in1k-s-int16-o1-20261103` | `s600/repvit_m1_1_dist_450e_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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
## 准备

在仓库根目录运行。`download.sh` 使用位置参数，`download.py` 使用命名参数，默认选择 `x5` 和 `m0_9`。

```bash
bash samples/vision/repvit/model/download.sh x5 m0_9
python3 samples/vision/repvit/model/download.py --target x5 --variant m1_1
```

在 X5 上使用 timm 权重时，指定完整变体名。

```bash
python3 samples/vision/repvit/model/download.py --target x5 --variant timm-m0-9-dist-450e-in1k
python3 samples/vision/repvit/runtime/python/main.py --target x5 --variant timm-m0-9-dist-450e-in1k --dry-run
```

以下命令下载 S100 模型并检查配置。使用 S100P 或 S600 时，将两条命令中的 `--target` 都改为 `s100p` 或 `s600`。

```bash
python3 samples/vision/repvit/model/download.py --target s100 --variant timm-m0-9-dist-450e-in1k-s-int16-o1-20261103
python3 samples/vision/repvit/runtime/python/main.py --target s100 --variant timm-m0-9-dist-450e-in1k-s-int16-o1-20261103 --dry-run
```

下载成功后脚本打印文件路径和 SHA-256，退出码为 0。脚本保留已有文件，大小或校验值不匹配时会报错。离线使用时，按表中路径复制对应文件，并保留来源网址和校验值。

<a id="accompanying-files"></a>
## 配套文件

命令行默认读取 `test_data/yurt.JPEG`，类别名称来自 `datasets/imagenet/imagenet_classes.names`。调用 Python 接口时若省略标签，返回的标签为类别 ID 字符串。

<a id="local-paths"></a>
## 本地路径

文件保存为 `samples/vision/repvit/model/<filename>`，默认运行选择该目录的 `RepViT_m0_9_224x224_nv12.bin`。外部 `--model-path` 必须同时指定精确 `--asset-id`，如 `x5:repvit:RepViT_m0_9_224x224_nv12.bin`。

下载器将 S 系列模型保存在对应的板卡子目录中。使用外部 S100 文件时，将 `/path/to/` 替换为实际目录。

```bash
python3 samples/vision/repvit/runtime/python/main.py --target s100 \
  --variant timm-m0-9-dist-450e-in1k-s-int16-o1-20261103 \
  --asset-id s:repvit:s100/repvit_m0_9_dist_450e_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm \
  --model-path /path/to/repvit_m0_9_dist_450e_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm \
  --test-img samples/vision/repvit/test_data/yurt.JPEG
```

<a id="formats-checksums"></a>
## 格式与校验

[X5 发布清单](../../../../docs/release/x5/models.yaml) 中 `m0_9`、`m1_0`、`m1_1` 的校验值为 `sha256: null (unknown)`。请保留下载脚本打印的 SHA-256，便于核对本地文件。

清单还列出了 timm X5 模型的 SHA-256。源权重、文件大小和校验值见 [converted.json](../conversion/converted.json)。

HBM 校验值见 [S 系列发布清单](../../../../docs/release/s/models.yaml)，各板卡的编译配置见[转换记录](../conversion/converted_targets_20261103.json)。
