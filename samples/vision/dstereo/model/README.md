English | [简体中文](README_cn.md)

# Model Artifacts — DStereo

<a id="artifacts"></a>
## Artifacts

DStereo ships five official precompiled TROS artifacts, one per supported target/variant pair. All five are mirrored on Alibaba Cloud OSS from `D-Robotics/hobot_stereonet@ddaa5d14` and are registered as `availability: download` in `docs/release/x5/models.yaml` and `docs/release/s/models.yaml`.

| Artifact | Format | Target | Variant | Input → Output | Stage | Source |
| --- | --- | --- | --- | --- | --- | --- |
| `DStereoV2.7_int16.bin` | `.bin` | x5 | v2.7 | NV12 `640×352` → `disp[1,9,88,160]` + `spx[1,9,352,640]` | stereo-depth-estimation | download |
| `S100_DStereoV2.4_416x640.hbm` | `.hbm` | s100 | v2.4 | split NV12 `640×416` → `disp[1,9,104,160]` + `spx[1,9,416,640]` | stereo-depth-estimation | download |
| `S100_DStereoV3.1.0_320x576_mix.hbm` | `.hbm` | s100 | v3.1 | split NV12 `504×280` → `disp_pred[1,320,576]` | stereo-depth-estimation | download |
| `S600_DStereoV2.4_640x416.hbm` | `.hbm` | s600 | v2.4 | split NV12 `640×416` → `disp[1,9,104,160]` + `spx[1,9,416,640]` | stereo-depth-estimation | download |
| `S600_DStereoV3.1.0_352x640.hbm` | `.hbm` | s600 | v3.1 | split NV12 `560×308` → `disp_pred[1,352,640]` | stereo-depth-estimation | download |

All five artifacts consume NV12 input. The X5 graph has two packed per-view inputs; the S100/S600 graphs have four split Y/UV inputs. `x5 + v2.4`, `x5 + v3.1`, `s100 + v2.7`, `s600 + v2.7`, variant `v3.2` and target `s100p` are not supported combinations and are rejected by the downloader and both runtimes. See [variants.json](variants.json) for the authoritative input/output geometry.

<a id="directory"></a>
## Directory structure

```text
model/
├── README.md          # English instructions
├── README_cn.md       # Chinese instructions
├── download.py        # Matrix selection from variants.json and verified download
├── download.sh        # Thin launcher for download.py
├── download_model.sh  # Compatibility launcher forwarding to download.sh
└── variants.json      # Supported target/variant matrix, URLs, sizes and SHA-256 values
```

Compiled `.bin` and `.hbm` files are not stored in this repository. They live under this directory only after preparation.

<a id="preparation"></a>
## Preparation

From the repository root, run the downloader with an explicit target and variant (or let `--target auto --variant auto` resolve from the local board):

```bash
# cwd: repository root
bash samples/vision/dstereo/model/download.sh --target s100 --variant v3.1
# expect: samples/vision/dstereo/model/S100_DStereoV3.1.0_320x576_mix.hbm
# verified against 158795616 bytes and SHA-256 059e85714888775cc1bb5f198cbac71d9c809eb1cc8a2823aba5257f2595cd78

# cwd: repository root
bash samples/vision/dstereo/model/download.sh --target all --variant all
# expect: all five artifacts listed above under samples/vision/dstereo/model/

# cwd: repository root
bash samples/vision/dstereo/model/download.sh --list
# expect: five tab-separated target/variant/filename/format/input_format/input_size/output_size/downloadable rows
```

Parameters:

- `--target auto|x5|s100|s600|all` (default `auto`, resolved from local board identity; an explicit target is required on a host without board identity).
- `--variant auto|v2.4|v2.7|v3.1|all` (default `auto`; `auto` maps `x5` to `v2.7` and `s100`/`s600` to `v3.1`).
- `--output-dir DIR` (default this `model/` directory).
- `--force`: re-download a staging file, verify it, then replace an existing destination.
- `--list`: print the complete five-row matrix and current status.

`download_model.sh` forwards all arguments to `download.sh`. Artifacts are fetched from the pinned official URLs below using the shared `utils.py_utils.assets.download_asset` helper, which writes to a temporary file and installs atomically only after the SHA-256 and byte-count checks pass. An existing file is verified and never overwritten; a hash or size mismatch fails without leaving a new artifact. With `--force`, a replacement is downloaded and verified into a staging file before replacing the destination. If the primary download fails, fetch the exact filename manually from the pinned URL below (or from the official `D-Robotics/hobot_stereonet` release) and place it under `model/`; a custom location can be passed to the runtimes with `--model`.

<a id="accompanying-files"></a>
## Accompanying Files

| File | Role | Required |
| --- | --- | --- |
| [`variants.json`](variants.json) | Supported target/variant matrix, input/output sizes, formats, URLs, byte counts and SHA-256 values read by both runtimes | yes |
| [`../test_data/left.png`](../test_data/left.png) | Default rectified left image for the CLI | yes for the default CLI run |
| [`../test_data/right.png`](../test_data/right.png) | Default rectified right image for the CLI | yes for the default CLI run |
| [`../test_data/source.json`](../test_data/source.json) | Provenance and calibration record (focal length, baseline, principal point, rectification note) for the bundled pair | no (reference metadata) |

<a id="local-paths"></a>
## Local Paths

- Artifacts: `samples/vision/dstereo/model/<filename>` where `<filename>` is the matrix filename for the selected target and variant.
- Python runtime `--model` default: the parser default is `null`; when omitted, the selected matrix filename resolves to `samples/vision/dstereo/model/<filename>`.
- C++ runtime `--model` default: resolved to `samples/vision/dstereo/model/<filename>` during option parsing when omitted.
- Downloader `--output-dir` default: `samples/vision/dstereo/model`.

<a id="formats-checksums"></a>
## Formats & Checksums

All five artifacts are published from `D-Robotics/hobot_stereonet` at commit `ddaa5d14c18e6004e84461fc6e43805007b01ef0`. The values below are recorded identically in [`variants.json`](variants.json) and in the platform release manifests.

| Artifact | Format | Size (bytes) | SHA-256 | Source of value |
| --- | --- | --- | --- | --- |
| `DStereoV2.7_int16.bin` | `.bin` | `9637355` | `4b9f4c54cdf5440339f3cdba6a5fc6d7e22634e718ed475d8459706fa7cc21f4` | `D-Robotics/hobot_stereonet@ddaa5d14` `model/x5/DStereoV2.7_int16.bin`; `variants.json` and `docs/release/x5/models.yaml` |
| `S100_DStereoV2.4_416x640.hbm` | `.hbm` | `28662432` | `03c3736073d93a06179ff43c655f2804c5f952144e6c67bf18931fb2868c8214` | `D-Robotics/hobot_stereonet@ddaa5d14` `model/s100/S100_DStereoV2.4_416x640.hbm`; `variants.json` and `docs/release/s/models.yaml` |
| `S100_DStereoV3.1.0_320x576_mix.hbm` | `.hbm` | `158795616` | `059e85714888775cc1bb5f198cbac71d9c809eb1cc8a2823aba5257f2595cd78` | `D-Robotics/hobot_stereonet@ddaa5d14` `model/s100/S100_DStereoV3.1.0_320x576_mix.hbm`; `variants.json` and `docs/release/s/models.yaml` |
| `S600_DStereoV2.4_640x416.hbm` | `.hbm` | `21378520` | `d92acf8fe0bd90f5057b6eb1452f5507da979d19e3bd8d28f01604fd5689450c` | `D-Robotics/hobot_stereonet@ddaa5d14` `model/s600/S600_DStereoV2.4_640x416.hbm`; `variants.json` and `docs/release/s/models.yaml` |
| `S600_DStereoV3.1.0_352x640.hbm` | `.hbm` | `350530992` | `41d41d4015dc4ff5c045f01c1c436d3dcb9ff7b85b5019e79a8707c10ffffc88` | `D-Robotics/hobot_stereonet@ddaa5d14` `model/s600/S600_DStereoV3.1.0_352x640.hbm`; `variants.json` and `docs/release/s/models.yaml` |

Download URLs:

- `DStereoV2.7_int16.bin`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_x5/dstereo/DStereoV2.7_int16.bin`
- `S100_DStereoV2.4_416x640.hbm`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100/dstereo/S100_DStereoV2.4_416x640.hbm`
- `S100_DStereoV3.1.0_320x576_mix.hbm`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100/dstereo/S100_DStereoV3.1.0_320x576_mix.hbm`
- `S600_DStereoV2.4_640x416.hbm`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s600/dstereo/S600_DStereoV2.4_640x416.hbm`
- `S600_DStereoV3.1.0_352x640.hbm`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s600/dstereo/S600_DStereoV3.1.0_352x640.hbm`
