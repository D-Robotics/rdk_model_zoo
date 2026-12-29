[English](README.md) | 简体中文

# VargConvNet 模型制品

<a id="artifacts"></a>
## 制品

按板卡下载分类模型。下表路径均相对于 `model/`。

| 目标板卡 | 变体 | 文件 |
| --- | --- | --- |
| `x5` | `vargconvnet` | `vargconvnet_224x224_nv12.bin` |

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

在仓库根目录运行。`download.sh` 使用位置参数，`download.py` 使用命名参数，默认选择 `x5` 和 `vargconvnet`。

```bash
bash samples/vision/vargconvnet/model/download.sh x5 vargconvnet
python3 samples/vision/vargconvnet/model/download.py --target x5 --variant vargconvnet
```

下载成功后脚本打印文件路径和 SHA-256，退出码为 0。脚本保留已有文件，大小或校验值不匹配时会报错。离线使用时，按表中路径复制对应文件，并保留来源网址和校验值。

<a id="accompanying-files"></a>
## 配套文件

命令行默认读取 `test_data/box_turtle.JPEG`，类别名称来自 `datasets/imagenet/imagenet_classes.names`。调用 Python 接口时若省略标签，返回的标签为类别 ID 字符串。

<a id="local-paths"></a>
## 本地路径

文件保存为 `samples/vision/vargconvnet/model/<filename>`，默认运行选择该目录的 `vargconvnet_224x224_nv12.bin`。外部 `--model-path` 必须同时指定精确 `--asset-id`，如 `x5:vargconvnet:vargconvnet_224x224_nv12.bin`。

<a id="formats-checksums"></a>
## 格式与校验

[X5 发布清单](../../../../docs/release/x5/models.yaml) 中 `vargconvnet` 的校验值为 `sha256: null (unknown)`。请保留下载脚本打印的 SHA-256，便于核对本地文件。
