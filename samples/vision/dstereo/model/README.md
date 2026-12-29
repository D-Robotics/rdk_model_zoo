English | [简体中文](README_cn.md)

# DStereo Model Artifacts

<a id="artifacts"></a>
## Artifacts

This directory provides five official precompiled DStereo models (from `D-Robotics/hobot_stereonet@ddaa5d14`), mirrored on Alibaba Cloud OSS and registered in the platform release manifests.

| Artifact | Format | Target | Variant | Input → Output | Source |
| --- | --- | --- | --- | --- | --- |
| `DStereoV2.7_int16.bin` | `.bin` | `x5` | `v2.7` | NV12 `640×352` → `disp[1,9,88,160]` + `spx[1,9,352,640]` | download |
| `S100_DStereoV2.4_416x640.hbm` | `.hbm` | `s100` | `v2.4` | split NV12 `640×416` → `disp[1,9,104,160]` + `spx[1,9,416,640]` | download |
| `S100_DStereoV3.1.0_320x576_mix.hbm` | `.hbm` | `s100` | `v3.1` | split NV12 `504×280` → `disp_pred[1,320,576]` | download |
| `S600_DStereoV2.4_640x416.hbm` | `.hbm` | `s600` | `v2.4` | split NV12 `640×416` → `disp[1,9,104,160]` + `spx[1,9,416,640]` | download |
| `S600_DStereoV3.1.0_352x640.hbm` | `.hbm` | `s600` | `v3.1` | split NV12 `560×308` → `disp_pred[1,352,640]` | download |

X5 graphs use two packed per-view NV12 inputs, while S100/S600 graphs use four split Y/UV inputs. See [`variants.json`](variants.json) for full tensor geometry.

<a id="directory"></a>
## Directory structure

```text
model/
├── README.md          # English guide
├── README_cn.md       # Chinese guide
├── download.py        # Matrix selector and SHA-256 verified downloader
├── download.sh        # Thin wrapper invoking download.py
├── download_model.sh  # Compatibility wrapper forwarding to download.sh
└── variants.json      # Supported matrix, URLs, byte sizes, and SHA-256 values
```

<a id="preparation"></a>
## Preparation

Run the downloader from the repository root:

```bash
# Download one target/variant pair (verifies byte length and SHA-256)
bash samples/vision/dstereo/model/download.sh --target s100 --variant v3.1

# Download all five artifacts
bash samples/vision/dstereo/model/download.sh --target all --variant all

# List the supported matrix
bash samples/vision/dstereo/model/download.sh --list
```

Options and verification behavior:

- `--target auto|x5|s100|s600|all`: default `auto` (reads local board identity; pass an explicit target on a host).
- `--variant auto|v2.4|v2.7|v3.1|all`: default `auto` (`x5 → v2.7`, `s100`/`s600 → v3.1`).
- `--output-dir DIR`: destination folder (default `samples/vision/dstereo/model/`); `--force` replaces an existing file after verification.
- Atomic install: downloads go to a staging file via `download_asset` and move into place only after byte size and SHA-256 pass. For manual setup, download from the URLs below into `model/`.

<a id="accompanying-files"></a>
## Accompanying Files

| File | Role | Required |
| --- | --- | --- |
| [`variants.json`](variants.json) | Supported matrix, tensor sizes, URLs, byte sizes, and SHA-256 metadata | yes |
| [`../test_data/left.png`](../test_data/left.png) | Default rectified left image | yes for default CLI |
| [`../test_data/right.png`](../test_data/right.png) | Default rectified right image | yes for default CLI |
| [`../test_data/source.json`](../test_data/source.json) | Provenance and calibration record for the bundled pair | no (reference metadata) |

<a id="local-paths"></a>
## Local Paths

- Downloader output: `samples/vision/dstereo/model/<filename>`.
- Python and C++ runtimes resolve `--model` to `samples/vision/dstereo/model/<filename>` when omitted.

<a id="formats-checksums"></a>
## Formats & Checksums

Byte sizes and SHA-256 digests match [`variants.json`](variants.json) and `docs/release/{x5,s}/models.yaml`:

| Artifact | Format | Size (bytes) | SHA-256 |
| --- | --- | --- | --- |
| `DStereoV2.7_int16.bin` | `.bin` | `9637355` | `4b9f4c54cdf5440339f3cdba6a5fc6d7e22634e718ed475d8459706fa7cc21f4` |
| `S100_DStereoV2.4_416x640.hbm` | `.hbm` | `28662432` | `03c3736073d93a06179ff43c655f2804c5f952144e6c67bf18931fb2868c8214` |
| `S100_DStereoV3.1.0_320x576_mix.hbm` | `.hbm` | `158795616` | `059e85714888775cc1bb5f198cbac71d9c809eb1cc8a2823aba5257f2595cd78` |
| `S600_DStereoV2.4_640x416.hbm` | `.hbm` | `21378520` | `d92acf8fe0bd90f5057b6eb1452f5507da979d19e3bd8d28f01604fd5689450c` |
| `S600_DStereoV3.1.0_352x640.hbm` | `.hbm` | `350530992` | `41d41d4015dc4ff5c045f01c1c436d3dcb9ff7b85b5019e79a8707c10ffffc88` |

Download URLs:

- `DStereoV2.7_int16.bin`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_x5/dstereo/DStereoV2.7_int16.bin`
- `S100_DStereoV2.4_416x640.hbm`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100/dstereo/S100_DStereoV2.4_416x640.hbm`
- `S100_DStereoV3.1.0_320x576_mix.hbm`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100/dstereo/S100_DStereoV3.1.0_320x576_mix.hbm`
- `S600_DStereoV2.4_640x416.hbm`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s600/dstereo/S600_DStereoV2.4_640x416.hbm`
- `S600_DStereoV3.1.0_352x640.hbm`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s600/dstereo/S600_DStereoV3.1.0_352x640.hbm`
