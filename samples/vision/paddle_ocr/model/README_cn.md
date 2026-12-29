[English](README.md) | 简体中文

# PaddleOCR 模型准备

<a id="artifacts"></a>
## 板卡与模型

按板卡和模型版本配对下载检测器与识别器。S 系列的 PP-OCRv3 用于 Python，S600 的 C++ 运行时使用 BSP 提供的 PP-OCRv6。

| 板卡 | 检测器 | 识别器 | 准备方式 |
| --- | --- | --- | --- |
| X5 | `en_PP-OCRv3_det_640x640_nv12.bin` | `en_PP-OCRv3_rec_48x320_rgb.bin` | `download.sh`，PP-OCRv3 英文模型 |
| S100 | `PP-OCRv6_det_infer-deploy_640x640_nv12.hbm` | `PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm` | `download.sh`，PP-OCRv6 |
| S600 | `PP-OCRv6_det_infer-deploy_640x640_nv12.hbm` | `PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm` | S600 BSP 模型，位于 `/opt/hobot/model/s600/basic/`；使用 C++ |

S100、S100P、S600 的英文 PP-OCRv3 文件名和摘要见[校验值](#formats-checksums)。[模型配置](converted_pairs.json)列出了配对关系和张量规格。

<a id="directory"></a>
## 目录结构

```text
model/
├── converted_pairs.json
├── download.sh
├── README.md
└── README_cn.md
```

<a id="preparation"></a>
## 准备步骤

在仓库根目录执行对应板卡的命令。主机安装 Python 和 PyYAML 后即可准备模型；命令会打印保存路径和文件 SHA-256。

[download.sh](download.sh) 调用 Python 入口的 `--prepare`，需要同时传入检测和识别模型 ID。省略 `--model-dir` 时使用运行时的默认路径。

X5 PP-OCRv3：

```bash
bash samples/vision/paddle_ocr/model/download.sh \
  --target x5 \
  --det-asset-id x5:paddleocr:en_PP-OCRv3_det_640x640_nv12.bin \
  --rec-asset-id x5:paddleocr:en_PP-OCRv3_rec_48x320_rgb.bin \
  --model-dir samples/vision/paddle_ocr/model
```

S100 PP-OCRv6：

```bash
bash samples/vision/paddle_ocr/model/download.sh \
  --target s100 \
  --det-asset-id s:paddle_ocr:s100/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm \
  --rec-asset-id s:paddle_ocr:s100/PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm \
  --model-dir samples/vision/paddle_ocr/model/s100
```

S 系列 PP-OCRv3 可从 `--list-models` 的同一组中复制两个 ID。以下以 S100P 为例。S100 运行 PP-OCRv3 时也要显式传入这两个参数，才能切换默认的 PP-OCRv6。

```bash
bash samples/vision/paddle_ocr/runtime/python/run.sh --list-models
bash samples/vision/paddle_ocr/model/download.sh --target s100p \
  --det-asset-id s:paddle_ocr:s100p/ppocrv3_en_det_640x640_nashm_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm \
  --rec-asset-id s:paddle_ocr:s100p/ppocrv3_en_rec_48x320_nashm_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm
```

S600 C++ 使用板卡上的 BSP 模型，请先检查文件：

```bash
test -s /opt/hobot/model/s600/basic/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm
test -s /opt/hobot/model/s600/basic/PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm
```

文件缺失时，从 S600 镜像或 BSP 模型包获取匹配的模型对并放入上述路径。存放到其他目录时，将 `--det-model-path` 和 `--rec-model-path` 传给 [C++ 入口](../runtime/cpp/README_cn.md#run)。

<a id="accompanying-files"></a>
## 配套文件

| 模型 | 词典 | 位置 |
| --- | --- | --- |
| PP-OCRv3 | 96 字符英文词表 | `runtime/python/contracts.py` 中的 `X5_ALPHABET` |
| PP-OCRv6 | PP-OCRv6 UTF-8 词典 | [`ppocrv6_dict.txt`](../test_data/s100/ppocrv6_dict.txt)，18,708 行 |

解码时加入 blank 类别，PP-OCRv6 另加末尾空格。Python `--vocabulary-path` 要求词典摘要与下表一致。C++ 渲染使用 `../test_data/FangSong.ttf`；通过 `--font-path` 选择其他字体。

<a id="local-paths"></a>
## 模型路径

- X5 Python 默认读取本示例下的 `model/<BIN 文件名>`。
- S 系列 Python 默认读取 `model/<target>/<HBM 文件名>`。
- C++ 在 S100 或 S600 上默认读取 `/opt/hobot/model/<板卡>/basic/<HBM 文件名>`。
- Python 使用自定义目录时，传入两个模型路径及对应资产 ID。准备命令的 `--model-dir` 设置保存目录，并按文件基本名保存模型对。

<a id="formats-checksums"></a>
## 格式与校验值

| 文件 | SHA-256 | 状态 |
| --- | --- | --- |
| `en_PP-OCRv3_det_640x640_nv12.bin` | null | 清单行未记录发布方摘要 |
| `en_PP-OCRv3_rec_48x320_rgb.bin` | null | 未记录发布方摘要 |
| `PP-OCRv6_det_infer-deploy_640x640_nv12.hbm` | null | 未记录发布方摘要 |
| `PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm` | null | 未记录发布方摘要 |
| `test_data/s100/ppocrv6_dict.txt` | `b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d` | 已记录；`--vocabulary-path` 替换时强制校验 |

S 系列 PP-OCRv3 的 SHA-256 来自 [S 系列清单](../../../../docs/release/s/models.yaml)。表中路径相对于 `model/`。

| 文件 | SHA-256 |
| --- | --- |
| `s100/ppocrv3_en_det_640x640_nashe_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm` | `9f4cc58a625e5425e6592fbb5f5a1093b05cf6e871d74f128d6218ee41dae50a` |
| `s100/ppocrv3_en_rec_48x320_nashe_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm` | `c7c3f7f5d8b20e8a5288a94debdbc2d1d19e9efb17644f120affd6df318774b3` |
| `s100p/ppocrv3_en_det_640x640_nashm_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm` | `33972984dbe5d93d70399e5021c9daffed20391df9b237b748021c46e9329b63` |
| `s100p/ppocrv3_en_rec_48x320_nashm_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm` | `5d5f6ec713231b32355885916ee3bacbbc9cb485278546d93b49fa30c884aca7` |
| `s600/ppocrv3_en_det_640x640_nashp_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm` | `835623fb3cd7775553a1864b0641203fcc9e6970d17261cf97d12eed81831c2e` |
| `s600/ppocrv3_en_rec_48x320_nashp_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm` | `f6850c58d3889b075a9997e2fdb210c775d00cfe86c3f35cd6cb4cbb9e697071` |

下载脚本会检查已有文件，并按清单校验 SHA-256。若显示 `sha256: null (unknown)`，脚本只打印本地计算的摘要。[X5 清单](../../../../docs/release/x5/models.yaml)和 S 系列清单提供下载地址。下载失败时可手动保存到上述路径。
