[English](README.md) | 简体中文

# 模型制品 — DStereo

<a id="artifacts"></a>
## 制品清单

DStereo 提供 5 组官方预编译 TROS 制品，每个受支持 target/variant 组合对应一个文件。5 个制品均来自 `D-Robotics/hobot_stereonet@ddaa5d14`，由阿里云 OSS 提供下载，并在 `docs/release/x5/models.yaml` 与 `docs/release/s/models.yaml` 中登记为 `availability: download`。

| 制品 | 格式 | Target | Variant | 输入 → 输出 | 阶段 | 来源 |
| --- | --- | --- | --- | --- | --- | --- |
| `DStereoV2.7_int16.bin` | `.bin` | x5 | v2.7 | NV12 `640×352` → `disp[1,9,88,160]` + `spx[1,9,352,640]` | stereo-depth-estimation | download |
| `S100_DStereoV2.4_416x640.hbm` | `.hbm` | s100 | v2.4 | split NV12 `640×416` → `disp[1,9,104,160]` + `spx[1,9,416,640]` | stereo-depth-estimation | download |
| `S100_DStereoV3.1.0_320x576_mix.hbm` | `.hbm` | s100 | v3.1 | split NV12 `504×280` → `disp_pred[1,320,576]` | stereo-depth-estimation | download |
| `S600_DStereoV2.4_640x416.hbm` | `.hbm` | s600 | v2.4 | split NV12 `640×416` → `disp[1,9,104,160]` + `spx[1,9,416,640]` | stereo-depth-estimation | download |
| `S600_DStereoV3.1.0_352x640.hbm` | `.hbm` | s600 | v3.1 | split NV12 `560×308` → `disp_pred[1,352,640]` | stereo-depth-estimation | download |

5 个制品均接收 NV12 输入：X5 计算图为每目一个打包张量的双输入，S100/S600 计算图为 4 个拆分 Y/UV 输入。`x5 + v2.4`、`x5 + v3.1`、`s100 + v2.7`、`s600 + v2.7`、版本 `v3.2` 与目标 `s100p` 均不受支持，下载脚本和两套运行时都会显式拒绝。精确的输入输出几何定义以 [variants.json](variants.json) 为准。

<a id="directory"></a>
## 目录结构

```text
model/
├── README.md          # 英文说明
├── README_cn.md       # 中文说明
├── download.py        # 基于 variants.json 的矩阵选择与带校验下载
├── download.sh        # download.py 的启动脚本
├── download_model.sh  # 转发到 download.sh 的兼容脚本
└── variants.json      # 受支持 target/variant 矩阵、URL、字节数与 SHA-256
```

仓库中不保存编译后的 `.bin` 与 `.hbm` 文件；完成准备后它们才会出现在本目录。

<a id="preparation"></a>
## 准备步骤

在仓库根目录执行下载脚本，显式指定目标板卡与版本（也可用 `--target auto --variant auto` 按本机板卡解析）：

```bash
# cwd：仓库根目录
bash samples/vision/dstereo/model/download.sh --target s100 --variant v3.1
# 预期：samples/vision/dstereo/model/S100_DStereoV3.1.0_320x576_mix.hbm
# 校验 158795616 字节与 SHA-256 059e85714888775cc1bb5f198cbac71d9c809eb1cc8a2823aba5257f2595cd78

# cwd：仓库根目录
bash samples/vision/dstereo/model/download.sh --target all --variant all
# 预期：上表全部 5 个制品写入 samples/vision/dstereo/model/

# cwd：仓库根目录
bash samples/vision/dstereo/model/download.sh --list
# 预期：打印 5 行制表符分隔的 target/variant/filename/format/input_format/input_size/output_size/downloadable
```

参数说明：

- `--target auto|x5|s100|s600|all`（默认 `auto`，按本机板卡身份解析；无板卡身份的主机需显式指定 target）。
- `--variant auto|v2.4|v2.7|v3.1|all`（默认 `auto`；`auto` 将 `x5` 映射为 `v2.7`，将 `s100`/`s600` 映射为 `v3.1`）。
- `--output-dir DIR`（默认当前 `model/` 目录）。
- `--force`：先下载到暂存文件并校验通过后再替换已有目标文件。
- `--list`：打印完整 5 行支持矩阵与当前状态。

`download_model.sh` 将全部参数转发给 `download.sh`。制品通过公共模块 `utils.py_utils.assets.download_asset` 从下方固定官方 URL 下载：先写临时文件，待 SHA-256 与字节数校验通过后再原子安装。已有文件会被校验而不会被覆盖；摘要或长度不匹配即失败，且不会留下新的制品文件。使用 `--force` 时，会先下载并校验到暂存文件，通过后再替换目标文件。若主下载路径失败，可从下方固定 URL 或 `D-Robotics/hobot_stereonet` 官方发布页手动获取同名文件并放入 `model/`；也可通过运行时的 `--model` 指定其他本地路径。

<a id="accompanying-files"></a>
## 伴随文件

| 文件 | 作用 | 必需 |
| --- | --- | --- |
| [`variants.json`](variants.json) | 两套运行时读取的受支持 target/variant 矩阵、输入输出尺寸、格式、URL、字节数与 SHA-256 | 是 |
| [`../test_data/left.png`](../test_data/left.png) | CLI 默认左目已校正图像 | 默认 CLI 运行需要 |
| [`../test_data/right.png`](../test_data/right.png) | CLI 默认右目已校正图像 | 默认 CLI 运行需要 |
| [`../test_data/source.json`](../test_data/source.json) | 内置测试图的来源与标定记录（焦距、基线、主点、校正说明） | 否（参考元数据） |

<a id="local-paths"></a>
## 本地路径

- 制品：`samples/vision/dstereo/model/<filename>`，`<filename>` 为所选 target/variant 对应的矩阵文件名。
- Python 运行时默认 `--model`：parser 默认值为 `null`；省略时解析为 `samples/vision/dstereo/model/<filename>`。
- C++ 运行时默认 `--model`：省略时在参数解析阶段解析为 `samples/vision/dstereo/model/<filename>`。
- 下载脚本默认 `--output-dir`：`samples/vision/dstereo/model`。

<a id="formats-checksums"></a>
## 格式与校验值

5 个制品均发布自 `D-Robotics/hobot_stereonet` 的提交 `ddaa5d14c18e6004e84461fc6e43805007b01ef0`。下表数值在 [`variants.json`](variants.json) 与平台发布清单中保持一致。

| 制品 | 格式 | 字节数 | SHA-256 | 数值来源 |
| --- | --- | --- | --- | --- |
| `DStereoV2.7_int16.bin` | `.bin` | `9637355` | `4b9f4c54cdf5440339f3cdba6a5fc6d7e22634e718ed475d8459706fa7cc21f4` | `D-Robotics/hobot_stereonet@ddaa5d14` `model/x5/DStereoV2.7_int16.bin`；`variants.json` 与 `docs/release/x5/models.yaml` |
| `S100_DStereoV2.4_416x640.hbm` | `.hbm` | `28662432` | `03c3736073d93a06179ff43c655f2804c5f952144e6c67bf18931fb2868c8214` | `D-Robotics/hobot_stereonet@ddaa5d14` `model/s100/S100_DStereoV2.4_416x640.hbm`；`variants.json` 与 `docs/release/s/models.yaml` |
| `S100_DStereoV3.1.0_320x576_mix.hbm` | `.hbm` | `158795616` | `059e85714888775cc1bb5f198cbac71d9c809eb1cc8a2823aba5257f2595cd78` | `D-Robotics/hobot_stereonet@ddaa5d14` `model/s100/S100_DStereoV3.1.0_320x576_mix.hbm`；`variants.json` 与 `docs/release/s/models.yaml` |
| `S600_DStereoV2.4_640x416.hbm` | `.hbm` | `21378520` | `d92acf8fe0bd90f5057b6eb1452f5507da979d19e3bd8d28f01604fd5689450c` | `D-Robotics/hobot_stereonet@ddaa5d14` `model/s600/S600_DStereoV2.4_640x416.hbm`；`variants.json` 与 `docs/release/s/models.yaml` |
| `S600_DStereoV3.1.0_352x640.hbm` | `.hbm` | `350530992` | `41d41d4015dc4ff5c045f01c1c436d3dcb9ff7b85b5019e79a8707c10ffffc88` | `D-Robotics/hobot_stereonet@ddaa5d14` `model/s600/S600_DStereoV3.1.0_352x640.hbm`；`variants.json` 与 `docs/release/s/models.yaml` |

下载 URL：

- `DStereoV2.7_int16.bin`：`https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_x5/dstereo/DStereoV2.7_int16.bin`
- `S100_DStereoV2.4_416x640.hbm`：`https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100/dstereo/S100_DStereoV2.4_416x640.hbm`
- `S100_DStereoV3.1.0_320x576_mix.hbm`：`https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100/dstereo/S100_DStereoV3.1.0_320x576_mix.hbm`
- `S600_DStereoV2.4_640x416.hbm`：`https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s600/dstereo/S600_DStereoV2.4_640x416.hbm`
- `S600_DStereoV3.1.0_352x640.hbm`：`https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s600/dstereo/S600_DStereoV3.1.0_352x640.hbm`
