[English](README.md) | 简体中文

# OSNet Python 特征提取

<a id="overview"></a>
## 用途

从一个已解码 RGB 人体块提取 512 维特征，CLI 制品选择与模型 API 分开。

<a id="directory"></a>
## 目录

main.py 构造模型并调用 predict；cli.py 管理参数、输入和输出；matching.py 完整实现三阶段；run.sh 转发参数。

<a id="environment"></a>
## 环境

- Python ≥3.10、NumPy、Pillow ≥9.1 和板端提供的 `hbm_runtime`。S100 也支持 Pillow 9.0.1。
- X5 使用 libdnn 1.24.5 和 HBRT 3.15.55.0。
- S100/S100P 使用 OS 4.0.5-Beta，S600 使用 5.1.0，均搭配 UCP/DNN 3.13.6 和 HBRT 4.7.5。

在仓库根目录安装主机检查所需的 Python 依赖。

```bash
python3 -m pip install -r samples/vision/osnet/requirements-host.txt
```

<a id="usage"></a>
## 使用

在 X5 的仓库根目录运行，先准备匹配 BIN 和 --fixtures。零参数使用固定输入首图；也可指定自有图像。正常退出 0，保存 (512,) float32 特征。

```bash
python3 samples/vision/osnet/runtime/python/main.py
python3 samples/vision/osnet/runtime/python/main.py --target x5 \
  --variant spatial-rgb-late8 --test-img /absolute/path/person_crop.jpg --output person.npy
python3 samples/vision/osnet/runtime/python/main.py --dry-run
```

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| --target | str | x5 | x5 / s100 / s100p / s600 / auto |
| --variant | str | spatial-rgb-late8 | Registered variant / 已登记版本 |
| --model-path | Path | null | Registered BIN/HBM filename / 已登记模型文件名 |
| --test-img | Path | null | Defaults to first prepared fixture crop / 默认固定输入首图 |
| --output | Path | feature.npy | NumPy feature file / NumPy 特征 |
| --raw | bool | false | Disable L2 / 不做 L2 |
| --dry-run | bool | false | Show selection without SDK / 无 SDK 预览 |
| --list-models | bool | false | List identities without SDK / 无 SDK 列表 |

<a id="results"></a>
## 结果

API 返回独立拥有内存的 NumPy float32 (512,) 数组。默认除以 max(norm,1e-12)，--raw 保留原值；不做 softmax，不返回类别或框。输出文件名没有 .npy 时由 np.save 添加。

<a id="integration-example"></a>
## 集成示例

前提：已准备默认 BIN 和 images.dat。在 X5 仓库根目录运行以下完整示例：

```python
from pathlib import Path
from samples.vision.osnet.runtime.python.cli import read_image
from samples.vision.osnet.runtime.python.matching import OSNet, OSNetConfig

image = read_image()  # first crop from prepared test_data/fixture/images.dat
model = OSNet(OSNetConfig(
    Path("samples/vision/osnet/model/spatial-rgb-late8.bin"), target="x5"))
feature = model.predict(image)
prepared = model.preprocess(image)
raw = model.infer(prepared)
same_feature = model.postprocess(raw)
print(feature.shape, same_feature.shape)
```

<a id="stage-io"></a>
## 三阶段输入输出

输入为 Pillow 图像或 H×W×3 uint8 RGB 数组。OpenCV BGR 图像须先转为 RGB。`preprocess` 使用 Pillow 双线性插值将整张裁剪图缩放至 128×256，返回按模型名和输入名组织的映射。

- X5 将 RGB 减 128 后按 int8 CHW 平面排列，再按 SDK 要求视为 `[1,256,128,3]`。
- S 系列使用 float32 NCHW `[1,3,256,128]`。先除以 255，再逐通道减去 `[.485,.456,.406]` 并除以 `[.229,.224,.225]`。

`infer` 返回按模型名和输出名组织的 SDK 映射。`postprocess` 复制 512 个有限 float32 值，可选 L2 归一化。

<a id="troubleshooting"></a>
## 故障排查

- 缺少 `images.dat` 时，使用 `--test-img` 或通过 `--fixtures` 导入 [X5 私有包](../../model/README_cn.md#preparation)。
- 板型或 SHA-256 不符时，核对 `--variant`、板卡及登记模型。`--target auto` 检查板型，版本仍由 `--variant` 指定。
- 自定义模型请按上述输入布局和输出类型核对后直接调用 `OSNet`。另见 [S 系列示例](../../evaluator/S_SERIES_cn.md)。
