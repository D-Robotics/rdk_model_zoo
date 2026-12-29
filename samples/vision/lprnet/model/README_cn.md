[English](README.md) | 简体中文

# LPRNet 模型

<a id="artifacts"></a>
## 制品清单

| 目标板卡 | 阶段 | asset ID | 文件 | 获取方式 |
|---|---|---|---|---|
| X5 | recognition | `x5:lprnet:lpr.bin` | `lpr.bin` | 发布下载 |

S 清单已登记三个独立转换的 Sirius LPRNet HBM，分别对应 S100/S100P/S600（2026-11-04），精确 ID 和 SHA-256 见 `docs/release/s/models.yaml`。随源提供的 `test_data/test_input.dat` 是输入制品，不是模型。

<a id="directory"></a>
## 目录结构

```text
model/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── download.py  # 准备模型文件
├── download.sh  # 模型准备命令
└── download_model.sh  # Shell 脚本
```

<a id="preparation"></a>
## 准备步骤

在仓库根目录中，于允许联网的环境显式运行下载器：

```bash
python3 -m samples.vision.lprnet.model.download \
  --target x5 --asset-id x5:lprnet:lpr.bin \
  --output-dir samples/vision/lprnet/model
```

成功判断是 `samples/vision/lprnet/model/lpr.bin` 存在且脚本打印 `Prepared...`。运行时不会下载或覆盖模型文件。

<a id="accompanying-files"></a>
## 伴随文件

- `../test_data/test_input.dat`：源提供的 float32 输入张量，27072 字节，reshape 为 `1x3x24x94`。
- `../test_data/example.jpg`：源视觉参考，不会送入运行时。

<a id="local-paths"></a>
## 本地路径

X5 默认使用 `samples/vision/lprnet/model/lpr.bin`。指定外部路径时，请同时提供匹配的资产 ID，例如 `--asset-id x5:lprnet:lpr.bin`。

<a id="formats-checksums"></a>
## 格式与校验值

`lpr.bin` 是 X5 `bin` 部署制品。active 清单 URL 为 `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/LPRNet/lpr.bin`，清单中发布者字段记录为 `sha256: null (unknown)`。该发布文件的观测 SHA-256 为 `f480391507b6d15274bfff90900acc3271f4e46ac9afd4bf7d0fee4aa50f91bc`，用于识别该副本的精确字节，跨主机可据此确认持有同一份文件。

## X5 Sirius FEATUREMAP 模型

以下模型使用指定的 Sirius 训练权重，接收按 `(pixel-127.5)/128` 归一化的 BGR float32 NCHW 张量。用 `prepare_input.py` 将裁剪好的车牌图片转换成输入张量，并通过完整的资产 ID 选择模型。

```bash
python3 -m samples.vision.lprnet.model.download --target x5 --asset-id x5:lprnet:lprnet_sirius_68class_24x94_bgr_featuremap_defaultptq_o2_20261104_bayese.bin
python3 -m samples.vision.lprnet.model.prepare_input --image /path/to/plate.jpg --output /path/to/plate.dat
python3 -m samples.vision.lprnet.runtime.python.main --target x5 --asset-id x5:lprnet:lprnet_sirius_68class_24x94_bgr_featuremap_defaultptq_o2_20261104_bayese.bin --test-bin /path/to/plate.dat
```

`lpr.bin` 的延迟数据仅适用于历史 X5 模型。
