English | [简体中文](README_cn.md)

# YOLO26 ReID models

<a id="artifacts"></a>
## Available models

Python and C++ use the same precompiled model for feature extraction. Select one board and one variant.

| `--target` | march | Filename suffix |
| --- | --- | --- |
| `x5` | bayes-e | `.bpu_bayese_448x448_nv12.bin` |
| `s100` | nash-e | `.bpu_nashe_448x448_nv12.hbm` |
| `s100p` | nash-m | `.bpu_nashm_448x448_nv12.hbm` |
| `s600` | nash-p | `.bpu_nashp_448x448_nv12.hbm` |

- **MSMT17** `--variant n` (default), `s`, `m`, `l` or `x` selects `yolo26<size>-reid`.
- **Market-1501** `n-market`, `s-market`, `m-market`, `l-market` or `x-market` selects `yolo26<size>-reid-market`.

<a id="directory"></a>
## Directory structure

```text
model/
├── artifacts.py       # OSS URLs, sizes and SHA-256 digests
├── download.py        # Download and verify one model
├── download.sh        # Shell entry point
└── download_model.sh  # Same options as download.sh
```

<a id="preparation"></a>
## Download

Run in `samples/vision/yolo26_reid/model`. The first two commands show release details. The last downloads the X5 model or checks an existing copy.

```bash
bash download.sh --list-models
bash download_model.sh --target x5 --variant n --dry-run
bash download_model.sh --target x5 --variant n
```

- Add `--target s100` to `--list-models` to list the ten S100 files.
- For an offline board, download on the host with an explicit target, copy the target folder here and rerun the download command to check the file. Move a mismatched copy aside before retrying.

<a id="accompanying-files"></a>
## Accompanying files

The model needs only a person crop, such as [person.jpg](../test_data/person.jpg). Compare the resulting vectors directly without a label file.

<a id="local-paths"></a>
## Local paths

Both runtimes look under `model/<target>/` by default. For a local build, pass the compiled file to `--model-path`.

```text
model/x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin
model/s100/yolo26n-reid-market.bpu_nashe_448x448_nv12.hbm
```

<a id="formats-checksums"></a>
## Formats and checksums

The downloader checks the byte count and SHA-256 against [artifacts.py](artifacts.py). The release manifests list [X5 BIN](../../../../docs/release/x5/models.yaml) and [S-series HBM](../../../../docs/release/s/models.yaml) files.

```bash
sha256sum x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin
```

<details>
<summary>SHA-256 by target and variant (40 files)</summary>

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `n` | `26799b5fb25d49e2f7f9956de6ee0560fd2dc0209dd06e7881c65b7df6850399` |
| `x5` | `n-market` | `5f0ed897834de73474df76e612761bdaa047b346eb77eb76b28bff1464fc27a0` |
| `x5` | `s` | `22c1fe8e085339f5e0924fa9a5a3232ca82eaa1d44f7248bc4b4220ae0e28e16` |
| `x5` | `s-market` | `85d7cd3b0b63edc2dc1cb9e4e41f5200f6be53668b4a55eac6d792368e0d5256` |
| `x5` | `m` | `2aeffbe08e1b654b54ed7215e3c1df187efc740d1abe5172574a614b5e59f7d4` |
| `x5` | `m-market` | `789a660ab228af615447bcd1293b82af5428e5aa9063c828d242be7f6333b8cf` |
| `x5` | `l` | `a4c9e86b41d2cf5d393ca5dded865344343410ea1557ba9197c0a7ff10d2a5b6` |
| `x5` | `l-market` | `652aa225d30b2d9de468ce2c5ca29fc754d6ddfd3df3f3c7b2d72366a1acdb66` |
| `x5` | `x` | `224160cf5a0e9f4aa10fc9e11d5cfa084bcff4a575c19fab500cdffb693d755e` |
| `x5` | `x-market` | `bfb28a0aa66087f1028ce95283e54e96dbbad92c7f298ca412804e2b09c0a6ca` |
| `s100` | `n` | `a02f9ddcf3d57558d920f0cb80ed23f323a0943d59fb7339830d19d071ee9acb` |
| `s100` | `n-market` | `a3e54479095f8775fccfa90491379ca36155ec0e358e40d7a62d05a36ab40290` |
| `s100` | `s` | `e84dcea9bb155df50624fc8b8c8a40c945d7ccf11a32cae40de8ec620a268f8f` |
| `s100` | `s-market` | `9bf5993bafe8dce6b76ff103d4f9f997403a2985d74586d73c042f7f054ad21a` |
| `s100` | `m` | `35e3afe5671277513c507ec70a6f3d6734f1924be3291e6f780f93ee011fe6f8` |
| `s100` | `m-market` | `e7c5041ffb011906d429e70e36e7538b405dce67c285c3d58dad3275c9119359` |
| `s100` | `l` | `368fd127d69f81fd3ff3880a0ebb1ece75d59f2787c0592431dc6f318472e3ca` |
| `s100` | `l-market` | `ecfa1fc123d40a5983d186149e53f3ebffcdc14b9bae506eb4809559dfc6c063` |
| `s100` | `x` | `ca142f808cb24750b0baf34eabb02367ae500f591edcceba7244ce1717354485` |
| `s100` | `x-market` | `0b79f7c076ff210b3c6f9f83e9842c629744c5c048dc5afd37ce988433f33ce7` |
| `s100p` | `n` | `de529c43e2a21aa03824c1eac3230ff9c696beab42ef07c784c25b39e6ba52f4` |
| `s100p` | `n-market` | `0536b7cabda3396e987b61dc5855be3da2359268be7f4ceb1344aafbea795ccc` |
| `s100p` | `s` | `ff767df9c1c5aa2cec146d109fde189f49931b2190794c40340d7cd445ec1263` |
| `s100p` | `s-market` | `10c395288451d6f55c5cc376b4b59d99594b8cd3480bbac8f5926d9a528748b6` |
| `s100p` | `m` | `4055a16a67c16e905add5894868049616c34f7ae982a8439e9f60229f3c3528d` |
| `s100p` | `m-market` | `2ac0498fb0c4b7a0b1a5c2e63ffa776d780fcaf2a7abae35eb30690145aa3533` |
| `s100p` | `l` | `ddde682b92d42b8a481e5ccda59390f66160e581b0ddf1288bd20c475b63c940` |
| `s100p` | `l-market` | `0bc0a2adbf27564801c0229c8d082433e0b4ebe21d317fc2be79e73555029b7d` |
| `s100p` | `x` | `2017e2b9e2ff52af4bd8e106c9fdd6527243514b9ec0c76e351e2489b5b06c57` |
| `s100p` | `x-market` | `7dded98b6516888374807e9a5e5fa53de52b391eb7597fa77825663b87b84091` |
| `s600` | `n` | `2f3ee1698cf64e734dd813ed4b4a71568cb1f6186e9c7065886ea7b6284638d5` |
| `s600` | `n-market` | `ebd0f1f51c0d273c371c22305dc1b3b74ef5f4ddf460357ac28605c7bd792285` |
| `s600` | `s` | `ddcc27851b06b57780ec0345f90dd4849fd6b8008a4471172210758f1ee62435` |
| `s600` | `s-market` | `3a4357f9e85e69578e9a954ec5473d3424b1b96711823a93375085b510833d5d` |
| `s600` | `m` | `7b2923ae5fddc43718704720200fbfa517ddb90d3d8b58d4d3bc9aad7cca52b4` |
| `s600` | `m-market` | `21c73e86004ae954fce829dabbbcdb32050daee603d2985f4ded42ee59843383` |
| `s600` | `l` | `500a4e3df72d50c227f953465d22bc8a69697465cee2f0bca55bbcb110857a8e` |
| `s600` | `l-market` | `eca55f2fc9a4c8ebe4e0133d584a990c2de5ee57f1d1d7039ad8240ae7affdce` |
| `s600` | `x` | `1aee14081949a5863eb6771a6f19c0ae79623e43e9b3e0f1b23fad7b12c75c09` |
| `s600` | `x-market` | `9af5f324a4e8e9c0933601835fb55803fbce741c11ee043198c4792bb2f7d8de` |

</details>
