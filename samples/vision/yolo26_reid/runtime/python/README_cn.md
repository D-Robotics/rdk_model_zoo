[English](README.md) | 简体中文

# YOLO26 ReID · Python

<a id="overview"></a>
## Python 推理

对单张 BGR 行人裁剪图执行 NV12 推理，返回 512 维 float64、L2 归一化的特征。裁剪图直接拉伸到 448×448（仅支持 `--resize-type 0`，其他值会被拒绝）。支持 `x5`、`s100`、`s100p` 和 `s600` 上的全部 10 个变体。

<a id="directory"></a>
## 目录结构

`run.sh` 调用 `main.py`，`cli.py` 选择制品并解析参数，`reid.py` 实现 `Yolo26ReID` 及其推理阶段。

<a id="environment"></a>
## 环境

使用 Python 3.10+、NumPy 和 OpenCV 4.x。板端推理需要匹配的 RDK 系统镜像和 `hbm_runtime`。`--help`、`--list-models` 与 `--dry-run` 可在无板端 SDK 的主机执行；实际推理需要板端运行时。

<a id="usage"></a>
## 使用

在本目录执行。默认输入图解析到样例的 `test_data/person.jpg`。

```bash
bash run.sh --help
bash run.sh --target x5 --dry-run
bash ../../model/download.sh --target x5
bash run.sh --target x5 --variant n --output result
bash run.sh --target x5 --variant n --test-img ../../test_data/person.jpg --no-save
```

成功标准为退出码 0：先输出解析出的目标板与制品路径，再输出 512 个浮点数的 JSON 数组，并在允许写盘时生成新的 `result/embedding.json`。使用 `--output DIR` 指定新目录；若目录已存在会抛出 `FileExistsError`，除非传入 `--no-save`。`--no-save` 仍把结果打印到标准输出，但不创建目录或文件。

<a id="parameters"></a>
## 参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--target` | `auto` | 目标板：auto、x5、s100、s100p 或 s600 |
| `--variant` | `n` | 模型变体：n、s、m、l、x 或 n-market、s-market、m-market、l-market、x-market |
| `--model-path` | `null` | 本地制品路径覆盖 |
| `--test-img` | `samples/vision/yolo26_reid/test_data/person.jpg` | 输入 BGR 行人裁剪图 |
| `--output` | `result` | 写入 `embedding.json` 的新目录 |
| `--list-models` | `false` | 列出发布地址、摘要、大小与路径并退出 |
| `--dry-run` | `false` | 仅解析并打印目标板与路径，不加载 SDK |
| `--no-save` | `false` | 禁止创建目录和写文件 |
| `--resize-type` | `0` | 缩放模式；仅接受 0（448×448 直接拉伸） |

`--target auto|x5|s100|s100p|s600` · `--variant n|s|m|l|x|n-market|s-market|m-market|l-market|x-market` · `--model-path PATH` · `--test-img PATH` · `--output DIR` · `--list-models` · `--dry-run` · `--no-save` · `--resize-type 0`

默认选择 `auto`、`n` 与 `test_data/person.jpg`。主机检查时显式指定目标板。`--list-models` 在 `auto` 下输出 40 行，在显式目标板下输出 10 行，每行列出 OSS 地址、SHA-256、字节数和本地路径。`--resize-type` 只接受 `0`；传入其他值会被参数解析器拒绝（退出码 2），`Yolo26ReID` 对任何非零值也会抛出 `ValueError`。`--model-path` 指定的制品仍必须符合所选目标板的 NV12 输入协议并输出 512 维特征。

<a id="results"></a>
## 结果

标准输出包含两行：`<target> <artifact-path>`，随后是包含 512 个有限浮点数的 JSON 数组。该数组为 L2 归一化的 float64 单位向量；写盘时保存为 `embedding.json`。`DIR/embedding.json` 保存同一 JSON 数组并附带换行。文件内容是 JSON 数组，不是包含类别分数的对象；不含检测框、阈值或置信度字段。`--no-save` 既不写文件也不创建目录。

全部 40/40 个目标板/变体组合均在 X5、S100、S100P、S600 真机上使用板端 `hbm_runtime` SDK 运行，百图 Python/C++ 一致性检查在全部组合通过，最小余弦相似度不低于 0.9999999999999994。十个变体的板端运行时实测吞吐（`hrt_model_exec`，单/双路）范围如下：

| 目标板 | HRT FPS（单路） | HRT FPS（双路） |
|---|---:|---:|
| X5 | 26.42–235.01 | 26.64–252.16 |
| S100 | 227.42–1757.14 | 243.61–3204.72 |
| S100P | 312.18–2162.75 | 338.06–3639.61 |
| S600 | 425.26–2415.40 | 474.63–4357.01 |

完整的逐变体精度、一致性与吞吐表见样例[预期结果](../../README_cn.md#expected-results)。

<a id="integration-example"></a>
## 集成示例

先准备 `model/x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin`，然后在 X5 的仓库根目录执行：

```python
import cv2
from samples.vision.yolo26_reid.runtime.python.reid import Yolo26ReID
from samples.vision.yolo26_reid.runtime.python.cli import model_path, ROOT

model = Yolo26ReID(model_path("x5", "n"), "x5", resize_type=0)
try:
    image = cv2.imread(str(ROOT / "test_data/person.jpg"))
    embedding = model.predict(image)
    print(embedding.shape, embedding.dtype)
finally:
    model.close()
```

`predict` 返回归调用方所有的 `float64` 数组，形状为 `(1, 512)`，模长为 1。同一流程也可写作 `postprocess(infer(preprocess(image)))`。

<a id="stage-io"></a>
## 阶段契约

`preprocess(image)` 接受非空的 HWC `uint8` BGR 数组，用 `cv2.resize` 直接拉伸到 448×448（忽略宽高比，仅存在拉伸模式 0），再经 `bgr_to_nv12_planes` 转为 NV12，返回 `{model_name: tensors}`。X5 使用单个打包输入 `images`，内容为拼接后的 Y 与 UV 字节（共 448×672 个 NV12 字节）。S100/S100P/S600 使用两个分离输入，名称为 `y`/`uv` 或 `images_y`/`images_uv`，形状分别为 `(1, 448, 448, 1)` 与 `(1, 224, 224, 2)`，类型为 `uint8`。

`infer(inputs)` 要求会话已打开，通过 `RuntimeSession.run` 同步提交一帧，返回独立复制的输出映射，在后续运行或 `close()` 后仍然有效。构造时要求模型数恰为 1、输出数为 1，输出形状为 `(1, 512)`、`(1, 512, 1, 1)` 或 `(1, 1, 1, 512)`，输出类型为 `float32`、`int8`、`int16` 或 `int32`；S 系列目标还允许 `uint8`。整数输出需要有效的 `SCALE` 量化元数据，scale 长度为 1 或 512。

`postprocess(outputs)` 校验输出形状与类型是否与绑定描述符一致，将整数张量反量化为 `float64`，重塑为 `(1, 512)` 并除以 float64 L2 范数。描述符不匹配、存在非有限值或范数为零时抛出 `ValueError`，成功时返回归调用方所有的 `(1, 512)` `float64` 数组。`predict(image)` 依次串接 `preprocess` → `infer` → `postprocess`。

<a id="troubleshooting"></a>
## 故障排查

- 缺少制品：将本地文件放到 `model/<target>/` 或传入 `--model-path`；`download.sh` 会下载并校验所选模型。
- 绑定或描述符报错：核对目标板与制品栈是否匹配（X5 为打包输入，S 为分离 Y/UV 输入）、输出是否为 512 维，以及量化输出是否带 `SCALE` 元数据。构造失败时会在抛出前关闭会话。
- 不支持的缩放类型：使用默认值 0 或省略该参数；其他值退出码为 2 或抛出 `ValueError`。
- 输出目录已存在：改用新的 `--output` 路径或追加 `--no-save`。
- 图像缺失：确认 `--test-img` 指向存在的图片；默认路径解析到样例的 `test_data/person.jpg`。
