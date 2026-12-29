English | [简体中文](README_cn.md)

# PaddleOCR model preparation

<a id="artifacts"></a>
## Models by board

Select a detector and recognizer for the same board and version. S-series PP-OCRv3 pairs use Python. The S600 C++ runtime uses the BSP’s PP-OCRv6 pair.

| Board | Detector | Recognizer | Preparation |
| --- | --- | --- | --- |
| X5 | `en_PP-OCRv3_det_640x640_nv12.bin` | `en_PP-OCRv3_rec_48x320_rgb.bin` | `download.sh`, PP-OCRv3 English |
| S100 | `PP-OCRv6_det_infer-deploy_640x640_nv12.hbm` | `PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm` | `download.sh`, PP-OCRv6 |
| S600 | `PP-OCRv6_det_infer-deploy_640x640_nv12.hbm` | `PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm` | S600 BSP models under `/opt/hobot/model/s600/basic/`; C++ only |

See [checksums](#formats-checksums) for English PP-OCRv3 filenames on S100, S100P and S600. The [model registry](converted_pairs.json) lists pairs and tensor specifications.

<a id="directory"></a>
## Directory structure

```text
model/
├── converted_pairs.json
├── download.sh
├── README.md
└── README_cn.md
```

<a id="preparation"></a>
## Preparation

Run the command for your board from the repository root. Preparation works on a host with Python and PyYAML and prints the saved files and their SHA-256 values.

[download.sh](download.sh) invokes the Python entry with `--prepare`. Supply both asset IDs. Omit `--model-dir` to save to the runtime’s default paths.

X5 PP-OCRv3:

```bash
bash samples/vision/paddle_ocr/model/download.sh \
  --target x5 \
  --det-asset-id x5:paddleocr:en_PP-OCRv3_det_640x640_nv12.bin \
  --rec-asset-id x5:paddleocr:en_PP-OCRv3_rec_48x320_rgb.bin \
  --model-dir samples/vision/paddle_ocr/model
```

S100 PP-OCRv6:

```bash
bash samples/vision/paddle_ocr/model/download.sh \
  --target s100 \
  --det-asset-id s:paddle_ocr:s100/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm \
  --rec-asset-id s:paddle_ocr:s100/PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm \
  --model-dir samples/vision/paddle_ocr/model/s100
```

For S-series PP-OCRv3, copy both IDs from a single `--list-models` entry. This example uses S100P. On S100, pass the S100 PP-OCRv3 IDs at inference too, since PP-OCRv6 is the default.

```bash
bash samples/vision/paddle_ocr/runtime/python/run.sh --list-models
bash samples/vision/paddle_ocr/model/download.sh --target s100p \
  --det-asset-id s:paddle_ocr:s100p/ppocrv3_en_det_640x640_nashm_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm \
  --rec-asset-id s:paddle_ocr:s100p/ppocrv3_en_rec_48x320_nashm_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm
```

For S600 C++, check the BSP pair on the board:

```bash
test -s /opt/hobot/model/s600/basic/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm
test -s /opt/hobot/model/s600/basic/PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm
```

If these files are absent, obtain the matching pair from the S600 image or BSP model package and place them at these paths. To keep them elsewhere, pass `--det-model-path` and `--rec-model-path` to the [C++ entry](../runtime/cpp/README.md#run).

<a id="accompanying-files"></a>
## Accompanying files

| Model | Dictionary | Location |
| --- | --- | --- |
| PP-OCRv3 | 96-character English alphabet | `X5_ALPHABET` in `runtime/python/contracts.py` |
| PP-OCRv6 | PP-OCRv6 UTF-8 dictionary | [`ppocrv6_dict.txt`](../test_data/s100/ppocrv6_dict.txt), 18,708 lines |

The decoder adds a blank class and, for PP-OCRv6, a trailing space. The Python `--vocabulary-path` requires the dictionary checksum below. C++ rendering uses `../test_data/FangSong.ttf`; choose a different font with `--font-path`.

<a id="local-paths"></a>
## Model paths

- X5 Python defaults to `model/<BIN filename>` under this sample.
- S-series Python defaults to `model/<target>/<HBM filename>`.
- C++ defaults to `/opt/hobot/model/<board>/basic/<HBM filename>` for S100 or S600.
- With a custom Python destination, pass both model paths and their corresponding asset IDs. `--model-dir` sets the preparation directory and saves the pair using their base filenames.

<a id="formats-checksums"></a>
## Formats and checksums

| File | SHA-256 | Status |
| --- | --- | --- |
| `en_PP-OCRv3_det_640x640_nv12.bin` | null | no publisher digest recorded for the manifest row |
| `en_PP-OCRv3_rec_48x320_rgb.bin` | null | no publisher digest recorded |
| `PP-OCRv6_det_infer-deploy_640x640_nv12.hbm` | null | no publisher digest recorded |
| `PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm` | null | no publisher digest recorded |
| `test_data/s100/ppocrv6_dict.txt` | `b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d` | recorded, enforced for `--vocabulary-path` replacements |

S-series PP-OCRv3 digests come from the [S manifest](../../../../docs/release/s/models.yaml). Paths are relative to `model/`.

| File | SHA-256 |
| --- | --- |
| `s100/ppocrv3_en_det_640x640_nashe_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm` | `9f4cc58a625e5425e6592fbb5f5a1093b05cf6e871d74f128d6218ee41dae50a` |
| `s100/ppocrv3_en_rec_48x320_nashe_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm` | `c7c3f7f5d8b20e8a5288a94debdbc2d1d19e9efb17644f120affd6df318774b3` |
| `s100p/ppocrv3_en_det_640x640_nashm_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm` | `33972984dbe5d93d70399e5021c9daffed20391df9b237b748021c46e9329b63` |
| `s100p/ppocrv3_en_rec_48x320_nashm_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm` | `5d5f6ec713231b32355885916ee3bacbbc9cb485278546d93b49fa30c884aca7` |
| `s600/ppocrv3_en_det_640x640_nashp_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm` | `835623fb3cd7775553a1864b0641203fcc9e6970d17261cf97d12eed81831c2e` |
| `s600/ppocrv3_en_rec_48x320_nashp_featuremap_int16_cpuptq_o1_bgrnorm_20261104_r02.hbm` | `f6850c58d3889b075a9997e2fdb210c775d00cfe86c3f35cd6cb4cbb9e697071` |

The script checks existing files and verifies each available publisher digest. For `sha256: null (unknown)` it reports the locally computed digest. If a download fails, use the [X5 manifest](../../../../docs/release/x5/models.yaml) or S manifest URL to save the file manually at the matching path.
