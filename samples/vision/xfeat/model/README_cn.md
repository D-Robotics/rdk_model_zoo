[English](README.md) | 简体中文

# XFeat 模型制品

<a id="artifacts"></a>
## CNN 文件

四个平台的模型均可从 OSS 下载并校验 SHA-256。

| Target | march | opset | NV12 | Python / C++ |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `xfeat_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `xfeat_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `xfeat_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `xfeat_s600.hbm` |

<a id="directory"></a>
## 目录

`download.sh` 将参数转发给 `download.py`，从发布清单（`docs/release/{x5,s}/models.yaml`）解析下载地址和 SHA-256。所有下载或编译产物均保存在仓库目录之外。

<a id="preparation"></a>
## 下载与本地编译

安装 `PyYAML` 后，从仓库根目录执行下载脚本。脚本校验 SHA-256，遇到哈希不匹配的已有文件时会停止下载并保留原文件。

- `--target {x5,s100,s100p,s600}` 选择板卡。
- `--output-dir DIR` 指定保存目录。
- `--with-images` 同时下载示例图 `ref.png` 和 `tgt.png`，可选。

```bash
export D="$HOME/xfeat-work"
bash samples/vision/xfeat/model/download.sh --target s100 --output-dir "$D/s100/compiled" --with-images
```

如需自行编译，按[导出与校准步骤](../conversion/README_cn.md)准备输入，并在对应 OE 中从仓库根目录执行编译。重试时使用新的输出目录。

```bash
export D="$HOME/xfeat-work"
TARGET=s100
OP=17
if [ "$TARGET" = x5 ]; then OP=11; fi
python3 -m samples.vision.xfeat.conversion.compile --export-dir "$D/export$OP" --images "$D/cal" --target "$TARGET" --output-dir "$D/$TARGET"
```

<a id="accompanying-files"></a>
## 伴随文件

保留 `manifest.json` 用于导出校验、`inputs.json` 追溯校准哈希、`config.yaml` 记录编译参数。推理仅需编译制品。

<a id="local-paths"></a>
## 路径

用 `--model-path` 显式指定 `$D/<target>/compiled/<文件名>`。

<a id="formats-checksums"></a>
## 校验值

| Target | OSS | SHA-256 |
|---|---|---|
| x5 | [xfeat_x5.bin](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_x5/xfeat/xfeat_x5.bin) · [ONNX](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/xfeat/xfeat_x5/v1/model.onnx) | `a493056b2e43cfd5a50991f620c7aea9cc6fe03410ac9df0296ed1136678e934` |
| s100 | [xfeat_s100.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100/xfeat/xfeat_s100.hbm) · [ONNX](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/xfeat/xfeat_s100/v1/model.onnx) | `9bc7dbaaa058f5c12c63e8a97e31b734bf943a33900de427a80eda195f05de22` |
| s100p | [xfeat_s100p.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100p/xfeat/xfeat_s100p.hbm) · [ONNX](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/xfeat/xfeat_s100p/v1/model.onnx) | `8a226c143158b1d6675cd7085e44d941e2e4a3866c019351781fe160b710a64d` |
| s600 | [xfeat_s600.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s600/xfeat/xfeat_s600.hbm) · [ONNX](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/xfeat/xfeat_s600/v1/model.onnx) | `a2adee68c19af51351801c3a4f0841d4d6bd01237efd41b6b1e5d67724529f21` |

发布配方使用 160 张校准图，分位数为 0.9999。S 系列启用 `--sensitive-int16`，X5 不指定混合精度。详见[转换说明](../conversion/README_cn.md)。
