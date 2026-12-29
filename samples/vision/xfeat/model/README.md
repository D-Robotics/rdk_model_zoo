English | [简体中文](README_cn.md)

# XFeat artifacts

<a id="artifacts"></a>
## CNN files

Verified model downloads are available for all four boards.

| Target | march | opset | NV12 | Python / C++ |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `xfeat_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `xfeat_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `xfeat_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `xfeat_s600.hbm` |

<a id="directory"></a>
## Directory

`download.sh` forwards arguments to `download.py`, which resolves URLs and SHA-256 digests from the release manifests (`docs/release/{x5,s}/models.yaml`). Store all downloaded and compiled files outside this repository tree.

<a id="preparation"></a>
## Download and local build

Install `PyYAML` and run the downloader from the repository root. It verifies SHA-256 and leaves existing files untouched if their hashes differ.

- `--target {x5,s100,s100p,s600}` selects the board.
- `--output-dir DIR` sets the destination.
- Optionally add `--with-images` to download `ref.png` and `tgt.png`.

```bash
export D="$HOME/xfeat-work"
bash samples/vision/xfeat/model/download.sh --target s100 --output-dir "$D/s100/compiled" --with-images
```

To compile locally instead, follow the [export and calibration steps](../conversion/README.md) then compile from the repository root with the matching OE. Use a fresh output directory for each retry.

```bash
export D="$HOME/xfeat-work"
TARGET=s100
OP=17
if [ "$TARGET" = x5 ]; then OP=11; fi
python3 -m samples.vision.xfeat.conversion.compile --export-dir "$D/export$OP" --images "$D/cal" --target "$TARGET" --output-dir "$D/$TARGET"
```

<a id="accompanying-files"></a>
## Related files

Keep `manifest.json` for export verification, `inputs.json` for calibration hashes and `config.yaml` for the compiler. Inference needs only the compiled file.

<a id="local-paths"></a>
## Paths

Pass `$D/<target>/compiled/<filename>` explicitly with `--model-path`.

<a id="formats-checksums"></a>
## Hashes

| Target | OSS | SHA-256 |
|---|---|---|
| x5 | [xfeat_x5.bin](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_x5/xfeat/xfeat_x5.bin) · [ONNX](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/xfeat/xfeat_x5/v1/model.onnx) | `a493056b2e43cfd5a50991f620c7aea9cc6fe03410ac9df0296ed1136678e934` |
| s100 | [xfeat_s100.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100/xfeat/xfeat_s100.hbm) · [ONNX](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/xfeat/xfeat_s100/v1/model.onnx) | `9bc7dbaaa058f5c12c63e8a97e31b734bf943a33900de427a80eda195f05de22` |
| s100p | [xfeat_s100p.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100p/xfeat/xfeat_s100p.hbm) · [ONNX](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/xfeat/xfeat_s100p/v1/model.onnx) | `8a226c143158b1d6675cd7085e44d941e2e4a3866c019351781fe160b710a64d` |
| s600 | [xfeat_s600.hbm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s600/xfeat/xfeat_s600.hbm) · [ONNX](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/xfeat/xfeat_s600/v1/model.onnx) | `a2adee68c19af51351801c3a4f0841d4d6bd01237efd41b6b1e5d67724529f21` |

Release builds use 160 calibration images and percentile 0.9999. Enable `--sensitive-int16` on S series only. See [conversion](../conversion/README.md).
