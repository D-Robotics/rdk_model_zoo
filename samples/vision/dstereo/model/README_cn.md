[English](README.md) | 简体中文

# DStereo 模型文件

<a id="artifacts"></a>
## 制品清单

本目录提供 5 组官方预编译 DStereo 模型（来自 `D-Robotics/hobot_stereonet@ddaa5d14`），均托管在阿里云 OSS 并登记在平台发布清单中。

| 制品 | 格式 | 平台 | 版本 | 输入 → 输出 | 来源 |
| --- | --- | --- | --- | --- | --- |
| `DStereoV2.7_int16.bin` | `.bin` | `x5` | `v2.7` | NV12 `640×352` → `disp[1,9,88,160]` + `spx[1,9,352,640]` | download |
| `S100_DStereoV2.4_416x640.hbm` | `.hbm` | `s100` | `v2.4` | split NV12 `640×416` → `disp[1,9,104,160]` + `spx[1,9,416,640]` | download |
| `S100_DStereoV3.1.0_320x576_mix.hbm` | `.hbm` | `s100` | `v3.1` | split NV12 `504×280` → `disp_pred[1,320,576]` | download |
| `S600_DStereoV2.4_640x416.hbm` | `.hbm` | `s600` | `v2.4` | split NV12 `640×416` → `disp[1,9,104,160]` + `spx[1,9,416,640]` | download |
| `S600_DStereoV3.1.0_352x640.hbm` | `.hbm` | `s600` | `v3.1` | split NV12 `560×308` → `disp_pred[1,352,640]` | download |

X5 使用每目一个打包 NV12 输入，S100/S600 使用 4 个拆分 Y/UV 输入；详细张量规格见 [`variants.json`](variants.json)。

<a id="directory"></a>
## 目录结构

```text
model/
├── README.md          # 英文说明
├── README_cn.md       # 中文说明
├── download.py        # 矩阵选择与 SHA-256 校验下载脚本
├── download.sh        # download.py 启动脚本
├── download_model.sh  # 转发到 download.sh 的兼容入口
└── variants.json      # 平台矩阵、下载 URL、字节数与 SHA-256 清单
```

<a id="preparation"></a>
## 准备步骤

在仓库根目录执行下载脚本：

```bash
# 下载指定平台与版本（自动校验字节数与 SHA-256）
bash samples/vision/dstereo/model/download.sh --target s100 --variant v3.1

# 下载全部 5 组模型
bash samples/vision/dstereo/model/download.sh --target all --variant all

# 查看完整支持矩阵
bash samples/vision/dstereo/model/download.sh --list
```

常用参数与校验行为：

- `--target auto|x5|s100|s600|all`：默认 `auto`（读取板卡身份；开发机需显式指定）。
- `--variant auto|v2.4|v2.7|v3.1|all`：默认 `auto`（`x5 → v2.7`，`s100`/`s600 → v3.1`）。
- `--output-dir DIR`：保存目录，默认当前 `model/` 目录；`--force` 校验通过后覆盖已有文件。
- 校验机制：通过公共 `download_asset` 先下至临时文件，SHA-256 与字节数全部通过后再原子落盘；如需手动放置，可从下文 URL 下载并放入 `model/` 目录。

<a id="accompanying-files"></a>
## 伴随文件

| 文件 | 作用 | 是否必需 |
| --- | --- | --- |
| [`variants.json`](variants.json) | 平台矩阵、张量尺寸、URL、字节数与 SHA-256 元数据 | 是 |
| [`../test_data/left.png`](../test_data/left.png) | 默认左目测试图 | 默认 CLI 运行必需 |
| [`../test_data/right.png`](../test_data/right.png) | 默认右目测试图 | 默认 CLI 运行必需 |
| [`../test_data/source.json`](../test_data/source.json) | 内置测试图的来源与标定参数记录 | 否（参考信息） |

<a id="local-paths"></a>
## 本地路径

- 下载默认输出路径：`samples/vision/dstereo/model/<filename>`。
- Python 与 C++ 运行时未传 `--model` 时，均自动解析到 `samples/vision/dstereo/model/<filename>`。

<a id="formats-checksums"></a>
## 格式与校验值

以下字节数与 SHA-256 与 [`variants.json`](variants.json) 及 `docs/release/{x5,s}/models.yaml` 一致：

| 制品 | 格式 | 大小 (bytes) | SHA-256 |
| --- | --- | --- | --- |
| `DStereoV2.7_int16.bin` | `.bin` | `9637355` | `4b9f4c54cdf5440339f3cdba6a5fc6d7e22634e718ed475d8459706fa7cc21f4` |
| `S100_DStereoV2.4_416x640.hbm` | `.hbm` | `28662432` | `03c3736073d93a06179ff43c655f2804c5f952144e6c67bf18931fb2868c8214` |
| `S100_DStereoV3.1.0_320x576_mix.hbm` | `.hbm` | `158795616` | `059e85714888775cc1bb5f198cbac71d9c809eb1cc8a2823aba5257f2595cd78` |
| `S600_DStereoV2.4_640x416.hbm` | `.hbm` | `21378520` | `d92acf8fe0bd90f5057b6eb1452f5507da979d19e3bd8d28f01604fd5689450c` |
| `S600_DStereoV3.1.0_352x640.hbm` | `.hbm` | `350530992` | `41d41d4015dc4ff5c045f01c1c436d3dcb9ff7b85b5019e79a8707c10ffffc88` |

下载地址：

- `DStereoV2.7_int16.bin`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_x5/dstereo/DStereoV2.7_int16.bin`
- `S100_DStereoV2.4_416x640.hbm`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100/dstereo/S100_DStereoV2.4_416x640.hbm`
- `S100_DStereoV3.1.0_320x576_mix.hbm`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s100/dstereo/S100_DStereoV3.1.0_320x576_mix.hbm`
- `S600_DStereoV2.4_640x416.hbm`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s600/dstereo/S600_DStereoV2.4_640x416.hbm`
- `S600_DStereoV3.1.0_352x640.hbm`: `https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_s600/dstereo/S600_DStereoV3.1.0_352x640.hbm`
