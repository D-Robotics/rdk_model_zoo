English | [简体中文](README_cn.md)

# YOLOv5 model artifacts

<a id="artifacts"></a>
## Artifacts

The historical manifest contains nine X5 artifacts and two S artifacts; converted additions are listed below. The `{size}` notation below is a documentation shorthand for each of `s`, `m`, `l`, and `x`; it is not a filename to pass literally.

| target | variant | filename | format | URL | SHA-256 |
|---|---|---|---|---|---|
| X5 | n-v7.0 | `yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | s-v2.0 | `yolov5s_tag_v2.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5s_tag_v2.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | m-v2.0 | `yolov5m_tag_v2.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5m_tag_v2.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | l-v2.0 | `yolov5l_tag_v2.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5l_tag_v2.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | x-v2.0 | `yolov5x_tag_v2.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5x_tag_v2.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | s-v7.0 | `yolov5s_tag_v7.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5s_tag_v7.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | m-v7.0 | `yolov5m_tag_v7.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5m_tag_v7.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | l-v7.0 | `yolov5l_tag_v7.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5l_tag_v7.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| X5 | x-v7.0 | `yolov5x_tag_v7.0_detect_640x640_bayese_nv12.bin` | bin | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yolov5x_tag_v7.0_detect_640x640_bayese_nv12.bin` | null (unknown) |
| S100 | x-672 | `s100/yolov5x_672x672_nv12.hbm` | hbm | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_s100/ultralytics_YOLO/yolov5x_672x672_nv12.hbm` | null (unknown) |
| S600 | x-672 | `s600/yolov5x_672x672_nv12.hbm` | hbm | `https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_s600/ultralytics_YOLO/yolov5x_672x672_nv12.hbm` | null (unknown) |

S100P converted detection profiles are listed below. Publisher checksums in the historical table remain `sha256: null (unknown)`; converted additions have exact digests.

Converted profiles `s-v2.0-native-20261102` and `n-v7.0-native-20261102` have independent filenames and exact manifest identities. Defaults remain X5 `n-v7.0` and S `x-672`. New models use 640×640 nearest-neighbor stretch and three NHWC float32 raw heads; new S F32 outputs bypass legacy dequantization. New S profiles bind the Python runtime; the historical C++ S32/672 adapter is incompatible. Board performance, accuracy and execution remain pending.

<a id="directory"></a>
## Directory structure

```text
model/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── download.py  # Prepare model files
├── download.sh  # Model preparation command
├── download_model.sh  # Shell command
├── converted_assets.json  # Converted detection asset identities
└── <target>/  # Manually prepared target-specific segmentation files
```

<a id="segment-artifacts"></a>
### Published v7.0 segmentation artifacts

The following paths are relative to the `model/` directory. Each model is standalone and contains the three anchor heads and mask prototype.

| Target | n-v7.0 | s-v7.0 | m-v7.0 | l-v7.0 | x-v7.0 |
|---|---|---|---|---|---|
| x5 | `x5/yolov5n-seg.bin` | `x5/yolov5s-seg.bin` | `x5/yolov5m-seg.bin` | `x5/yolov5l-seg.bin` | `x5/yolov5x-seg.bin` |
| s100 | `s100/yolov5n-seg.hbm` | `s100/yolov5s-seg.hbm` | `s100/yolov5m-seg.hbm` | `s100/yolov5l-seg.hbm` | `s100/yolov5x-seg.hbm` |
| s100p | `s100p/yolov5n-seg.hbm` | `s100p/yolov5s-seg.hbm` | `s100p/yolov5m-seg.hbm` | `s100p/yolov5l-seg.hbm` | `s100p/yolov5x-seg.hbm` |
| s600 | `s600/yolov5n-seg.hbm` | `s600/yolov5s-seg.hbm` | `s600/yolov5m-seg.hbm` | `s600/yolov5l-seg.hbm` | `s600/yolov5x-seg.hbm` |

All 20 combinations are published on OSS with recorded SHA-256 digests in `docs/release/{x5,s}/models.yaml` and can be fetched via `download.sh --task segment` (or compiled locally from the official [YOLOv5 v7.0 checkpoints](https://github.com/ultralytics/yolov5/releases/tag/v7.0) via the [conversion guide](../conversion/README.md#segment-v7)).

<a id="preparation"></a>
## Preparation

Run from the repository root in an environment where explicit network access is allowed. Use the explicit `--variant`/`--output-dir` spelling below so the prepared artifact lands at a known path:

```bash
python3 -m samples.vision.yolov5.model.download \
  --target x5 --variant n-v7.0 \
  --output-dir samples/vision/yolov5/model
```

For S100/S600, use `--target s100 --variant x-672` or `--target s600 --variant x-672`. The script creates the nested target path and prints the observed digest plus the publisher value (`unknown`). It downloads only the selected manifest row. `run.sh` and runtime never call this helper.

<a id="segment-preparation"></a>
## Preparation for instance segmentation

Download and verify any published v7.0 segmentation model directly from the repository root:

```bash
bash samples/vision/yolov5/model/download.sh --task segment --list-models
bash samples/vision/yolov5/model/download.sh --task segment --target x5 --variant n-v7.0
```

Alternatively, compile locally with the toolchain, pinned upstream release, checkpoint and calibration inputs specified in the [conversion guide](../conversion/README.md#segment-v7). Compile each size into a distinct output directory for each board. For example, after compiling YOLOv5n for X5 into `seg-n-x5/`, verify and copy the generated artifact using its conversion manifest:

```bash
target=x5
size=n
compiled=seg-n-x5
extension=bin
python3 - "$compiled" "$target" "$size" "$extension" <<'PYCODE'
import hashlib, json, shutil, sys
from pathlib import Path

output, target, size, extension = sys.argv[1:]
output = Path(output)
manifest = json.loads((output / "conversion-manifest.json").read_text())
artifact = output / manifest["artifact"]
if manifest["platform"] != target or artifact.suffix != "." + extension:
    raise ValueError(artifact)
digest = hashlib.sha256()
with artifact.open("rb") as source:
    for block in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(block)
if digest.hexdigest() != manifest["artifact_sha256"]:
    raise ValueError("Artifact SHA-256 mismatch")
destination = Path(f"samples/vision/yolov5/model/{target}/yolov5{size}-seg.{extension}")
destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(artifact, destination)
print(destination)
PYCODE
```

For S100, S100P or S600, set `target=s100`, `target=s100p` or `target=s600`, `extension=hbm` and `compiled` to the corresponding compiler output directory. For another model size, change `size` to s, m, l or x and compile the matching upstream weights. Keep the original compiler report, manifest and artifact hash with the artifact. To preview or run the prepared model from repository root on the matching board:

```bash
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target "$target" --variant "${size}-v7.0" --dry-run
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target "$target" --variant "${size}-v7.0"
```

<a id="accompanying-files"></a>
## Accompanying files

- `../test_data/coco_classes.names` is the 80-line COCO label file used only for visualization.
- `../test_data/bus.jpg` is the X5 default image; `../test_data/kite.jpg` is the S default image.
- The `conversion/` YAMLs are X5 source configuration references, not model binaries.

<a id="local-paths"></a>
## Local paths

With the commands above, X5 files are under `samples/vision/yolov5/model/`; S files are under `samples/vision/yolov5/model/s100/` or `model/s600/`. Custom detection `--model-path` must be paired with an exact matching `--asset-id`. For segmentation both runtimes default to `model/<target>/yolov5<size>-seg.bin` on X5 and `model/<target>/yolov5<size>-seg.hbm` on S, or accept an explicit manually prepared `--model-path` without `--asset-id`.

<a id="formats-checksums"></a>
## Formats and checksums

Historical X5 artifacts use `.bin`, Bayes-e and compact NV12 at 640×640; historical S100/S600 artifacts use target-relative `.hbm` files and split NV12 at 672×672. Historical publisher SHA-256 values are `null`; converted 640×640 detection additions below have exact recorded digests. Segmentation uses `.bin` on X5 and `.hbm` on all S boards, 640×640 NV12, with published SHA-256 checksums verified by `download.sh --task segment` (for local self-compiled builds, preserve the hash recorded by `conversion-manifest.json`).

<a id="license"></a>
## License

The repository helper follows Apache-2.0. The v7.0 upstream source is GPL-3.0; see [upstream notice](../conversion/UPSTREAM_NOTICE.md). Model provenance and any upstream weight license remain tied to the manifest/source release.

<!-- completed-s-converted-20261102 -->
<a id="converted-s-artifacts"></a>
## Converted S artifacts

| Target | Variant | Artifact | Board |
|---|---|---|---|
| S100 | `n-v7.0-native-20261102` | `s100/yolov5n_tag_v7.0_native_640x640_nashe_nv12_20261102.hbm` | not-run |
| S600 | `n-v7.0-native-20261102` | `s600/yolov5n_tag_v7.0_native_640x640_nashp_nv12_20261102.hbm` | not-run |
| S100 | `s-v2.0-native-20261102` | `s100/yolov5s_tag_v2.0_native_640x640_nashe_nv12_20261102.hbm` | not-run |
| S600 | `s-v2.0-native-20261102` | `s600/yolov5s_tag_v2.0_native_640x640_nashp_nv12_20261102.hbm` | not-run |

```bash
python3 -m samples.vision.yolov5.model.download --target s100 --variant n-v7.0-native-20261102
python3 -m samples.vision.yolov5.runtime.python.main --target s100 --variant n-v7.0-native-20261102 --dry-run
```

These 640×640 profiles use split UINT8 Y/UV inputs and three NHWC float32 raw heads. Python bindings and host parity are checked; board inference, accuracy and performance are not-run. Historical 672×672 C++ bindings are incompatible. Exact URLs, SHA-256 and model license are in `docs/release/s/models.yaml` and the public release manifest.
<!-- /completed-s-converted-20261102 -->

<!-- converted-all-20261103 -->

<a id="converted-s-profiles"></a>
## Converted S profiles (2026-11-03)

These independent profiles passed conversion, complete OE collection and actual HBM metadata binding. Source weights, graphs, per-target recipes, calibration counts and digests are in [converted_targets_20261103.json](../conversion/converted_targets_20261103.json).

| Target | Native variant | Components | Calibration photographs |
| --- | --- | --- | ---: |
| s100p | `n-v7.0-native-20261102-s100p-o1-20261103` | model | 200 |
| s100p | `s-v2.0-native-20261102-s100p-o1-20261103` | model | 200 |

```bash
python3 samples/vision/yolov5/model/download.py --target s100p --asset-id s:yolov5:s100p/yolov5n_tag_v7.0_native_640x640_nashm_nv12_20261103_o1.hbm
python3 samples/vision/yolov5/runtime/python/main.py --target s100p --variant n-v7.0-native-20261102-s100p-o1-20261103 --asset-id s:yolov5:s100p/yolov5n_tag_v7.0_native_640x640_nashm_nv12_20261103_o1.hbm --model-path /path/to/yolov5n_tag_v7.0_native_640x640_nashm_nv12_20261103_o1.hbm --test-img samples/vision/yolov5/test_data/kite.jpg
```

Substitute the actual file paths. Multi-component tasks require every component together. Historical defaults and measurements retain their original identities. Board smoke, dataset accuracy, Runtime 1/2 and C++ 1/2 are `not-run` for these profiles.
