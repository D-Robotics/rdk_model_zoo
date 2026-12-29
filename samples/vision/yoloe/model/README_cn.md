[English](README.md) | 简体中文

# YOLOE 模型制品

用 `download.sh` 下载清单中的模型。

要自行编译 v8s/m/l、11s/m/l 或 26n/s/m/l/x PF 模型，请按[转换指南](../conversion/README_cn.md)使用 `--local-graph`。

<a id="artifacts"></a>
## 制品

按板卡和变体选择下表中的 16 个原始发布模型。Python 可直接读取 S 系列的浮点和 SCALE 量化输出。

| 制品 ID | 目标 | 变体 | 输出类型 |
| --- | --- | --- | --- |
| `x5:yoloe:yoloe_11s_seg_pf_bayese_640x640_nv12.bin` | x5 | 11s | 浮点 |
| `x5:yoloe:yoloe_11m_seg_pf_bayese_640x640_nv12.bin` | x5 | 11m | 浮点 |
| `x5:yoloe:yoloe_11l_seg_pf_bayese_640x640_nv12.bin` | x5 | 11l | 浮点 |
| `s:yoloe11_seg:yoloe_11s_seg_pf_nashe_640x640_nv12.hbm` | s100 | 11s | 原生 SCALE 输出 (Python) |
| `s:yoloe11_seg:yoloe_11m_seg_pf_nashe_640x640_nv12.hbm` | s100 | 11m | 原生 SCALE 输出 (Python) |
| `s:yoloe11_seg:yoloe_11l_seg_pf_nashe_640x640_nv12.hbm` | s100 | 11l | 原生 SCALE 输出 (Python) |
| `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12.hbm` | s100 | 26n | 原生 SCALE 输出 (Python / C++) |
| `s:yoloe26_seg:nash-e/yoloe_26s_seg_pf_nashe_640x640_nv12.hbm` | s100 | 26s | 原生 SCALE 输出 (Python / C++) |
| `s:yoloe26_seg:nash-e/yoloe_26m_seg_pf_nashe_640x640_nv12.hbm` | s100 | 26m | 原生 SCALE 输出 (Python / C++) |
| `s:yoloe26_seg:nash-e/yoloe_26l_seg_pf_nashe_640x640_nv12.hbm` | s100 | 26l | 原生 SCALE 输出 (Python / C++) |
| `s:yoloe26_seg:nash-e/yoloe_26x_seg_pf_nashe_640x640_nv12.hbm` | s100 | 26x | 原生 SCALE 输出 (Python / C++) |
| `s:yoloe26_seg:nash-m/yoloe_26n_seg_pf_nashm_640x640_nv12.hbm` | s100p | 26n | 原生 SCALE 输出 (Python / C++) |
| `s:yoloe26_seg:nash-m/yoloe_26s_seg_pf_nashm_640x640_nv12.hbm` | s100p | 26s | 原生 SCALE 输出 (Python / C++) |
| `s:yoloe26_seg:nash-m/yoloe_26m_seg_pf_nashm_640x640_nv12.hbm` | s100p | 26m | 原生 SCALE 输出 (Python / C++) |
| `s:yoloe26_seg:nash-m/yoloe_26l_seg_pf_nashm_640x640_nv12.hbm` | s100p | 26l | 原生 SCALE 输出 (Python / C++) |
| `s:yoloe26_seg:nash-m/yoloe_26x_seg_pf_nashm_640x640_nv12.hbm` | s100p | 26x | 原生 SCALE 输出 (Python / C++) |

<a id="directory"></a>
## 目录结构

```text
model/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── converted_assets.json  # 转换模型的文件名及摘要
├── download.py  # 准备模型文件
├── download.sh  # 模型准备命令
└── vocabulary.py  # 有序词表校验值
```

<a id="preparation"></a>
## 准备

```bash
# cwd: repository root
bash samples/vision/yoloe/model/download.sh --target x5 --variant 11s
```

下载失败或哈希不符会非零退出；已存在且哈希不符的文件不覆盖。离线复制原制品后使用精确 `--asset-id` 与 `--model-path`。Python 入口可使用 S 原制品，按运行时 SCALE 元数据反量化整数输出头。

```bash
# cwd: repository root; original quantized publication only
bash samples/vision/yoloe/model/download.sh --target s100p --variant 26n
```

<a id="accompanying-files"></a>
## 配套文件

- [classes.names](../test_data/classes.names) 的 4585 行对应模型类别 ID，CLI 会校验文件摘要。请保留原始顺序。
- 可将示例图 [office_desk.jpg](../test_data/office_desk.jpg) 换成自己的图片。

<a id="local-paths"></a>
## 本地路径

- 省略模型路径（默认 `--model-path=null`）时读取 `model/<target>/<manifest filename>`，S26 保留 `nash-e/` 或 `nash-m/`。指定 `--output-dir` 时下载器在其后拼接清单文件名。
- X5 和 S100 默认 `11s`，S100P 默认 `26n`。S600 请指定变体。省略变体时，精确的 `--asset-id` 可确定变体。
- 本地浮点 HBM 需同时指定 `--model-path` 与 `--local-float-sha256`。如有对应发布模型，`source_asset_id` 记录其协议来源。

按[转换指南](../conversion/README_cn.md)检查 ONNX、校准并编译。对标为 `compiled_unverified` 的 `_float` 文件，请检查十路 NHWC float32 输出并在对应板卡上试跑。

## X5 模型文件大小

| 模型 | 下载 | 大小 (MB) |
| --- | --- | ---: |
| YOLOE-11s-Seg-PF | [yoloe_11s_seg_pf_bayese_640x640_nv12.bin](https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yoloe/yoloe_11s_seg_pf_bayese_640x640_nv12.bin) | 13.17 |
| YOLOE-11m-Seg-PF | [yoloe_11m_seg_pf_bayese_640x640_nv12.bin](https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yoloe/yoloe_11m_seg_pf_bayese_640x640_nv12.bin) | 26.73 |
| YOLOE-11l-Seg-PF | [yoloe_11l_seg_pf_bayese_640x640_nv12.bin](https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yoloe/yoloe_11l_seg_pf_bayese_640x640_nv12.bin) | 32.83 |

<a id="formats-checksums"></a>
## 格式与校验和

X5 为 BIN，S 为 HBM。已知值取自活跃发布清单；S11 发布哈希未知，相邻制品摘要不互用。

| 制品 ID | SHA-256 | 来源 |
| --- | --- | --- |
| `x5:yoloe:yoloe_11s_seg_pf_bayese_640x640_nv12.bin` | `8b997e9148a1797a3196f6230c1db2029b85ebdd69bd39ad609577723af3f8fa` | `docs/release/x5/models.yaml` |
| `x5:yoloe:yoloe_11m_seg_pf_bayese_640x640_nv12.bin` | `ec5607ba89bb981b8155db18a9cd2af9c006ade2474de5de7a0bb34185aa9e31` | `docs/release/x5/models.yaml` |
| `x5:yoloe:yoloe_11l_seg_pf_bayese_640x640_nv12.bin` | `a5ab9d7912bd6d44187c1075a621bbdef36ff3717d16d3246b09f347828a9ed2` | `docs/release/x5/models.yaml` |
| `s:yoloe11_seg:yoloe_11s_seg_pf_nashe_640x640_nv12.hbm` | `null (unknown)` | `docs/release/s/models.yaml` |
| `s:yoloe11_seg:yoloe_11m_seg_pf_nashe_640x640_nv12.hbm` | `null (unknown)` | `docs/release/s/models.yaml` |
| `s:yoloe11_seg:yoloe_11l_seg_pf_nashe_640x640_nv12.hbm` | `null (unknown)` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12.hbm` | `bf4a03cb75fcfe67cdf6549ef0dec9541b5ae009cdef05e7879a4af9c75a5439` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-e/yoloe_26s_seg_pf_nashe_640x640_nv12.hbm` | `a27c313dc922b778d3537187c7b55a82f87b826edc66abdef027e15770243ee6` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-e/yoloe_26m_seg_pf_nashe_640x640_nv12.hbm` | `d257d502a5245de823cdb76cc734974a1568e68bff02bece232895db29aceeef` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-e/yoloe_26l_seg_pf_nashe_640x640_nv12.hbm` | `695cd10aba09873bb9cd4f838113882945e979c745514185c7ab6f5cb17690c4` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-e/yoloe_26x_seg_pf_nashe_640x640_nv12.hbm` | `119a6b069b32282915948e161f548b7b22136b765b70101c33d22680ac6fef24` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-m/yoloe_26n_seg_pf_nashm_640x640_nv12.hbm` | `58922c669bcccec7a00c11719db6c3b9c4eaa4e0388b58bd120fda914fe9d048` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-m/yoloe_26s_seg_pf_nashm_640x640_nv12.hbm` | `73f838c5d52a73451b8af50002c020d571d8fd75beeb29c54e0a6c956e0c45a5` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-m/yoloe_26m_seg_pf_nashm_640x640_nv12.hbm` | `8621baa458a94d3d1946665609633f1ecdd930efeeebe91d975f822ffd273af4` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-m/yoloe_26l_seg_pf_nashm_640x640_nv12.hbm` | `314df1d0d60c839f9ff4248ab0d4ff2adc3cc8e514a8e9cf9acca62527696738` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-m/yoloe_26x_seg_pf_nashm_640x640_nv12.hbm` | `2abf9d30dd487f2d5eb53444b7272a71d7be18265a39bd463cfd5b0cd6c14539` | `docs/release/s/models.yaml` |

<a id="converted-x5-11s-2026-11-02"></a>
## X5 11s（2026-11-02）

下载脚本和 Python/C++ 启动器均可指定 `--target x5 --variant 11s-native-20261102`。默认仍为 `11s`。

| 属性 | 值 |
| --- | --- |
| 制品 ID | `x5:yoloe:yoloe_11s_seg_pf_bayese_640x640_nv12_float_20261102.bin` |
| 大小 | 12,841,075 字节 |
| SHA-256 | `352e8b8e4b445a8223c2a76a7fdad5594b3317a6ea04e47cd70bdc2066fdc7df` |
| 许可 | [AGPL-3.0 与权重来源](../conversion/UPSTREAM_NOTICE.md) |
| 校准 | OE X5 1.2.8，200 张 COCO 图片 |
| 导出对照 | 3 张实图与 seed-0 随机输入 |
| ONNX 输入 | FLOAT32 NCHW `[1,3,640,640]` |
| BIN 描述符 | INT8 NHWC `[1,640,640,3]` |
| 输出 | 十个 NHWC FLOAT32 输出头，4585 类有序词表 |

线性等比缩放后截断尺寸，填充 127，RGB 只除以 255 一次。SDK 使用全范围 packed NV12，按 float32 系数计算，取左上角色度样本，再截断为 uint8。

OE 报告中十路输出的余弦相似度为 0.798033–0.981209，未注明比较样本数。数据集精度请用[评估器](../evaluator/README_cn.md)测量。

## S100 转换规格（2026-11-03）

`26n-native-cal32-20261103-o1` · S100 / nash-e · OE 3.7.0 (hb_compile 3.5.3, HMCT 2.6.5, HBDK 4.7.5) · O1.

该 float32 HBM 使用独立的 32 张 COCO 训练图片校准。下列命令用于定位历史版本。部署前请查看 [YOLOE-26 转换限制](../conversion/README_cn.md#source-model)。

| 用途 | 完整制品 ID | SHA-256 | 字节数 |
| --- | --- | --- | ---: |
| model | `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1.hbm` | `00340e52995a559be99fce15909babc7cad09e66785f8a596ab71f67bdeb61c4` | 167770984 |

```bash
bash samples/vision/yoloe/model/download.sh --target s100 --variant 26n-native-cal32-20261103-o1
python3 samples/vision/yoloe/runtime/python/main.py --target s100 --variant 26n-native-cal32-20261103-o1 --test-img /path/to/image.jpg
```

源码、权重、ONNX、实际配置、原生配方与 OE 摘要见 [converted.json](../conversion/converted.json)。

## S 系列模型规格（2026-11-03）

[converted_targets_20261103.json](../conversion/converted_targets_20261103.json) 列出各板卡的权重、计算图、配方、校准图片数量与摘要。

| 目标 | 变体 | 组件 | 校准图片 |
| --- | --- | --- | ---: |
| s100 | `26n-native-cal32-cpuptq-20261103-o1` | model | 32 |
| s100p | `26n-native-cal32-cpuptq-20261103-o1` | model | 32 |
| s600 | `26n-native-cal32-cpuptq-20261103-o1` | model | 32 |

```bash
python3 samples/vision/yoloe/model/download.py --target s100 --asset-id s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm
python3 samples/vision/yoloe/runtime/python/main.py --target s100 --variant 26n-native-cal32-cpuptq-20261103-o1 --asset-id s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm --model-path /path/to/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm --test-img samples/vision/yoloe/test_data/office_desk.jpg
```

请换成实际文件路径。先在目标板卡上检查预测结果，再测量 COCO 精度、Runtime 1/2 并发与 C++ 单流和双流吞吐量。

<a id="cpu-ptq"></a>
## S 系列 CPU PTQ 模型（2026-11-04）

各板卡的 INT16 PTQ 配置、编译器元数据和 OE 报告见 `converted_targets_20261103.json`。下表包括上述三款 26n 模型和 S600 11s 模型。

| 目标 | 变体 | 清单文件标识 | SHA-256 | 字节数 |
|---|---|---|---|---:|
| s100 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `6582c867d89472f3b5c6aed29944fb15768fcc07adb376965dd831c617a0ed30` | 167799968 |
| s100p | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-m/yoloe_26n_seg_pf_nashm_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `9358de5bc440818e81cd51fbdf669e68b65dbc32060b95fabc7304e5238ad0f2` | 174226456 |
| s600 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-p/yoloe_26n_seg_pf_nashp_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `bd831c5607a7091c19d63ba4e8ffa0db41d9b818f3a65139550fb19010253efd` | 12553336 |
| s600 | `11s-int16-cal32-cpuptq-s-o1-20261103` | `s:yoloe11_seg:nash-p/yoloe_11s_seg_pf_nashp_640x640_nv12_float_20261103_o1_cpuptq.hbm` | `d0f400a5e1f7d9fe59cbde4b0b0b9841c16b19588d67b660bd7305dfeb5520e5` | 54169136 |

## X5 混合精度权重

在仓库根目录运行。可选 `11s-int16`、`11m-int16`、`11l-int16`、`v8s-int16`、`v8m-int16` 或 `v8l-int16`。三个分类头为 INT16，其余七个输出为 FP32。

```bash
python3 samples/vision/yoloe/model/download.py --target x5 --variant 11m-int16
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m-int16
```

| 规格 | 资产 ID | SHA-256 |
|---|---|---|
| `11s-int16` | `x5:yoloe:yoloe_11s_seg_pf_bayese_640x640_nv12_cls_int16.bin` | `cbb5534008c0670f317d068c562dcd6ec38dc8bff1da7bdfdc16aa692f905dcf` |
| `11m-int16` | `x5:yoloe:yoloe_11m_seg_pf_bayese_640x640_nv12_cls_int16.bin` | `3dde4e9a245bffc7569c10b0457e402305ee371b51bc73dc6c7135f7365de479` |
| `11l-int16` | `x5:yoloe:yoloe_11l_seg_pf_bayese_640x640_nv12_cls_int16.bin` | `dd64f9f66fcd406569a244d1172e86ca0e0e04a4170ad1d1161d662db70339f7` |
| `v8s-int16` | `x5:yoloe:yoloe_v8s_seg_pf_bayese_640x640_nv12_cls_int16.bin` | `02ea489b436e27f4356e6c332b5522ba96d2c969b0dd25243e0b36f29cefa517` |
| `v8m-int16` | `x5:yoloe:yoloe_v8m_seg_pf_bayese_640x640_nv12_cls_int16.bin` | `91a2a7ffa44bf860276907797b7e663c48e2cdb07009eaafe2ddc392250bccb2` |
| `v8l-int16` | `x5:yoloe:yoloe_v8l_seg_pf_bayese_640x640_nv12_cls_int16.bin` | `53e2c35a96993d0faa2237242be0b88a153e6b8797f098d216b5837e185cabb4` |
