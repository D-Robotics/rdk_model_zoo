[English](README.md) | 简体中文

# ConvNeXt 模型制品

<a id="artifacts"></a>
## 模型清单

每行对应一个可下载的单阶段分类模型。下载脚本从 [X5 清单](../../../../docs/release/x5/models.yaml)和 [S 系列清单](../../../../docs/release/s/models.yaml)读取文件名和下载地址。

| `--target` | `--variant` | 相对 `model/` 的路径 |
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
## 目录结构

```text
model/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── __init__.py  # Python 脚本
├── download.py  # 准备模型文件
└── download.sh  # 模型准备命令
```

<a id="preparation"></a>
## 准备步骤

X5 默认使用 `atto`。在 S 系列板卡上，请用 `--variant` 指定对应版本。

从仓库根目录选择一条命令下载模型。使用 Shell 脚本时，第一个参数是板卡，第二个参数是模型版本。

```bash
bash samples/vision/convnext/model/download.sh x5
bash samples/vision/convnext/model/download.sh x5 nano
python3 samples/vision/convnext/model/download.py --target x5 --variant atto-d2
python3 samples/vision/convnext/model/download.py --target x5 --variant timm-femto-d1-in1k
python3 samples/vision/convnext/model/download.py --target s100 --variant timm-femto-d1-in1k-s-int16-o1-20261103
python3 samples/vision/convnext/model/download.py --target s100p --variant timm-femto-d1-in1k-s-int16-o1-20261103
python3 samples/vision/convnext/model/download.py --target s600 --variant timm-atto-d2-s-int16-cpuptq-o1-20261104
```

下载脚本先检查文件长度和清单中已有的 SHA-256，成功后保存文件、打印计算出的摘要并以 0 退出。若已有文件校验失败，请先移走该文件再重试。

<a id="accompanying-files"></a>
## 随伴文件

分类运行还需要每行一个类别的 ImageNet 标签文件：
`datasets/imagenet/imagenet_classes.names`。该文件已检入仓库，无需下载。

<a id="local-paths"></a>
## 本地路径

[Python 运行时](../runtime/python/README_cn.md#usage)默认从 `model/` 读取 X5 文件，从 `model/s100/`、`model/s100p/` 或 `model/s600/` 读取 S 系列文件。

自定义 `--model-path` 时，同时传入 `--list-models` 列出的完整 `--asset-id`。以下分别为 X5 和 S100 示例。

- `x5:convnext:ConvNeXt_atto_224x224_nv12.bin`
- `s:convnext:s100/convnext_femto_d1_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm`

<a id="formats-checksums"></a>
## 格式与校验值

- X5 的 `.bin` 接收打包的 NV12 数据，S 系列的 `.hbm` 分别接收 Y 和 UV 张量。两者均输出 1,000 个 float32 分类分数（logits）。
- 下表列出发布清单中的 SHA-256。`null (unknown)` 表示清单未提供校验值。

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

X5 的 `atto-d2` 文件大小为 4,528,264 字节。权重版本见 [Atto D2 转换说明](../conversion/README_cn.md#source-model)。
