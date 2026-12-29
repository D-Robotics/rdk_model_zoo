English | [简体中文](README_cn.md)

# ConvNeXt model artifacts

<a id="artifacts"></a>
## Artifacts

Each row identifies one downloadable classifier. The downloader reads file names and URLs from the [X5](../../../../docs/release/x5/models.yaml) and [S-series](../../../../docs/release/s/models.yaml) manifests.

| `--target` | `--variant` | File under `model/` |
| --- | --- | --- |
| `x5` | `atto` | `ConvNeXt_atto_224x224_nv12.bin` |
| `x5` | `nano` | `ConvNeXt_nano_224x224_nv12.bin` |
| `x5` | `pico` | `ConvNeXt_pico_224x224_nv12.bin` |
| `x5` | `femto` | `ConvNeXt_femto_224x224_nv12.bin` |
| `x5` | `atto-d2` | `convnext_atto_d2_bayese_224x224_nv12.bin` |
| `x5` | `timm-femto-d1-in1k` | `convnext_femto_d1_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-pico-d1-in1k` | `convnext_pico_d1_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-nano-d1h-in1k` | `convnext_nano_d1h_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-femto-d1-in1k-s-int16-o1-20261103` | `s100/convnext_femto_d1_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-nano-d1h-in1k-s-int16-o1-20261103` | `s100/convnext_nano_d1h_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-pico-d1-in1k-s-int16-o1-20261103` | `s100/convnext_pico_d1_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-atto-d2-s-int16-cpuptq-o1-20261104` | `s100/convnext_atto_d2_nashe_224x224_nv12_float_int16_cpuptq_20261104_20261103_o1.hbm` |
| `s100p` | `timm-femto-d1-in1k-s-int16-o1-20261103` | `s100p/convnext_femto_d1_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-nano-d1h-in1k-s-int16-o1-20261103` | `s100p/convnext_nano_d1h_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-pico-d1-in1k-s-int16-o1-20261103` | `s100p/convnext_pico_d1_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-atto-d2-s-int16-cpuptq-o1-20261104` | `s100p/convnext_atto_d2_nashm_224x224_nv12_float_int16_cpuptq_20261104_20261103_o1.hbm` |
| `s600` | `timm-femto-d1-in1k-s-int16-o1-20261103` | `s600/convnext_femto_d1_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-nano-d1h-in1k-s-int16-o1-20261103` | `s600/convnext_nano_d1h_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-pico-d1-in1k-s-int16-o1-20261103` | `s600/convnext_pico_d1_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-atto-d2-s-int16-cpuptq-o1-20261104` | `s600/convnext_atto_d2_nashp_224x224_nv12_float_int16_cpuptq_20261104_20261103_o1.hbm` |

<a id="directory"></a>
## Directory structure

```text
model/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── __init__.py  # Python script
├── download.py  # Prepare model files
└── download.sh  # Model preparation command
```

<a id="preparation"></a>
## Preparation

X5 defaults to `atto`. Select an S-series variant explicitly with `--variant`.

Run the command for your chosen model from the repository root. The shell wrapper takes the target first and the variant second.

```bash
bash samples/vision/convnext/model/download.sh x5
bash samples/vision/convnext/model/download.sh x5 nano
python3 samples/vision/convnext/model/download.py --target x5 --variant atto-d2
python3 samples/vision/convnext/model/download.py --target x5 --variant timm-femto-d1-in1k
python3 samples/vision/convnext/model/download.py --target s100 --variant timm-femto-d1-in1k-s-int16-o1-20261103
python3 samples/vision/convnext/model/download.py --target s100p --variant timm-femto-d1-in1k-s-int16-o1-20261103
python3 samples/vision/convnext/model/download.py --target s600 --variant timm-atto-d2-s-int16-cpuptq-o1-20261104
```

The downloader checks the content length and any published SHA-256 before installing the file. It prints the computed digest and exits with code 0 on success. If an existing file fails verification, move it aside before retrying.

<a id="accompanying-files"></a>
## Accompanying files

Use the checked-in one-label-per-line ImageNet class file at run time: `datasets/imagenet/imagenet_classes.names`.

<a id="local-paths"></a>
## Local paths

The [Python runtime](../runtime/python/README.md#usage) looks for X5 files directly under `model/` and S-series files under `model/s100/`, `model/s100p/` or `model/s600/`.

For a custom `--model-path`, copy the full `--asset-id` from `--list-models`. Examples for X5 and S100 follow.

- `x5:convnext:ConvNeXt_atto_224x224_nv12.bin`
- `s:convnext:s100/convnext_femto_d1_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm`

<a id="formats-checksums"></a>
## Formats and checksums

- X5 `.bin` files take one packed NV12 buffer. S-series `.hbm` files take separate Y and UV tensors. Both return 1,000 float32 logits.
- The table lists publisher SHA-256 values. `null (unknown)` means the manifest omits the digest.

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `atto` | `null (unknown)` |
| `x5` | `nano` | `null (unknown)` |
| `x5` | `pico` | `null (unknown)` |
| `x5` | `femto` | `null (unknown)` |
| `x5` | `atto-d2` | `c334e6c87ae202a0ef8d78b4506ecdab7fafb4684ce720fc4407f9bf990ea101` |
| `x5` | `timm-femto-d1-in1k` | `804ffffe492c320387eceb894623cd49140b91c1f6edc10347fc3c0d18864054` |
| `x5` | `timm-pico-d1-in1k` | `c5f30d22fbc01d8cc9fde89bfec638536ee71f1840ee2dbba1098dfbea350428` |
| `x5` | `timm-nano-d1h-in1k` | `489c2c71296bb57034e6840cbb7657453ae2fdf939ea75c26d14911fb0756401` |
| `s100` | `timm-femto-d1-in1k-s-int16-o1-20261103` | `cb319432948c347e66f162b9e82e1b73a78057cb96b45f1f6b74a28f172d705a` |
| `s100` | `timm-nano-d1h-in1k-s-int16-o1-20261103` | `f9f42942208a2eb3344baf021c7fb600cf5904ec09c760e1d8c1619d1c2e43cc` |
| `s100` | `timm-pico-d1-in1k-s-int16-o1-20261103` | `68643b8abe6c7f5c07d11cbeac6d0b6e8b0c270642199e74aa5394f421f3bc9c` |
| `s100` | `timm-atto-d2-s-int16-cpuptq-o1-20261104` | `f7eb82c0c0254226b1bde5b25eb5c8ad94e68ca29925d38ae07ffb977755cfc6` |
| `s100p` | `timm-femto-d1-in1k-s-int16-o1-20261103` | `9a5872c8fc59e67fa9a0f547c49b4b28335687aeaee7aff8c5f56c5595fe076b` |
| `s100p` | `timm-nano-d1h-in1k-s-int16-o1-20261103` | `f332dec8d8733a6e6df0fb610d66c20f810f2da39e73d0d85a4341ed08b90bb7` |
| `s100p` | `timm-pico-d1-in1k-s-int16-o1-20261103` | `7fe60a68ad79eff41f8eaf7a1c10b4c879543dee17a2b752eaedd69a5c084bdd` |
| `s100p` | `timm-atto-d2-s-int16-cpuptq-o1-20261104` | `24ee0ede15c7354b0a9f6379299e38d852eaf94e7679c24ff018c91b872759ea` |
| `s600` | `timm-femto-d1-in1k-s-int16-o1-20261103` | `09e48d946d6b6ebcf6f182cafc80eff5f45251c1c2cc47defd3cf4ccecd251f5` |
| `s600` | `timm-nano-d1h-in1k-s-int16-o1-20261103` | `ccd8e103ed1f82ecf9db72af76dfc2bbb3e4e8ab80e5d62c8eb37dcfdc7c63de` |
| `s600` | `timm-pico-d1-in1k-s-int16-o1-20261103` | `e12ab7dcf817e0d49aa1005c786dd540b6b4e2da028fc768f0503409b3b436c9` |
| `s600` | `timm-atto-d2-s-int16-cpuptq-o1-20261104` | `d8a4c3663d916f951c9257e52ef0c42fe8355633182772b1fd972f1300f8f65d` |

The X5 `atto-d2` file is 4,528,264 bytes. See the [Atto D2 recipe](../conversion/README.md#source-model) for the source revision.
