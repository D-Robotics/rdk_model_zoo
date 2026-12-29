[English](README.md) | 简体中文

# YOLO26 ReID 模型转换

<a id="source-model"></a>
## 源模型

使用包含 `ReidModel` 的 [Ultralytics](https://github.com/ultralytics/ultralytics) 源码。向模型提供方获取权重及对应的 SHA-256，许可见 [AGPL-3.0 声明](UPSTREAM_NOTICE.md)。

| 权重 | 源文件 | 要求 |
| --- | --- | --- |
| MSMT17 | `yolo26{n,s,m,l,x}-reid.onnx` | 静态 FP32 图，NCHW RGB 输入，`BatchNormalization` 后接 `Div` 输出单个 512 维归一化向量 |
| Market-1501 | `yolo26{n,s,m,l,x}-reid-market.pt` | Ultralytics `YOLO` 可加载为 `ReidModel`，`embed_dim == 512`、`train_args.imgsz == 448`，训练数据为 Market-1501 |

脚本将输入固定为 `[1, 3, 448, 448]`，取最后一个 `Div` 之前的特征。L2 归一化由运行时在推理后完成。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── export.py                 # 导出编译用 ONNX
├── prepare_calibration.py    # 为两套工具链准备 Market-1501 校准图
├── ptq_yamls/
│   ├── x5/                   # 10 份 X5 配置
│   └── s/                    # 30 份 S100、S100P 与 S600 配置
├── UPSTREAM_NOTICE.md
└── licenses/
```

<a id="toolchain-targets"></a>
## 工具链与目标

| 目标 | march | OE | 输入 | 编译器 | `optimize_level` |
| --- | --- | --- | --- | --- | --- |
| `x5` | bayes-e | v1.2.8 | `./onnx/<name>_op11.onnx` | `hb_mapper makertbin` | `O3` |
| `s100` | nash-e | v3.7.0 | `./onnx/<name>_op17.onnx` | `hb_compile` | `O2` |
| `s100p` | nash-m | v3.7.0 | `./onnx/<name>_op17.onnx` | `hb_compile` | `O2` |
| `s600` | nash-p | v3.7.0 | `./onnx/<name>_op17.onnx` | `hb_compile` | `O2` |

- **X5** 镜像 `openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8-py310`，数据目录 `./calibration/x5`，配置 `optimization: set_Softmax_input_int8,set_Softmax_output_int8`。
- **S 系列** 镜像 `ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0`，数据目录 `./calibration/s`，`extra_params` 下的 `input_no_padding` 和 `output_no_padding` 均为 `true`。

<a id="export"></a>
## 导出

在导出环境安装 torch、带 ReID 的 ultralytics、onnx、onnxruntime、onnxslim、NumPy 和 OpenCV。从 `samples/vision/yolo26_reid/conversion` 开始执行。

将 `yolo26n-reid.onnx` 放入 `WEIGHTS_DIR`（默认 `$HOME/yolo26_reid_work/weights`），把 `SHA256` 设为该文件的发布摘要。每次导出使用新路径。

```bash
SRC="$PWD"
WORK_DIR="${WORK_DIR:-$HOME/yolo26_reid_work}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$WORK_DIR/weights}"
mkdir -p "$WORK_DIR/onnx"
cd "$WORK_DIR"
for op in 11 17; do
  python3 "$SRC/export.py" --weights "$WEIGHTS_DIR/yolo26n-reid.onnx" --sha256 "$SHA256" --opset "$op" --output "onnx/yolo26n-reid_op${op}.onnx"
done
```

导出 Market-1501 版前，先将 `SHA256` 改为 `.pt` 文件的摘要。其他尺寸需同步替换输入和输出文件名中的 `n`。脚本另存 opset 17 参考图 `<output-stem>.normalized.onnx`。

```bash
for op in 11 17; do
  python3 "$SRC/export.py" --weights "$WEIGHTS_DIR/yolo26n-reid-market.pt" --sha256 "$SHA256" --opset "$op" --output "onnx/yolo26n-reid-market_op${op}.onnx"
done
```

- **X5** 转为 opset 11，`ir_version=7`。
- **S 系列** 保留 opset 17，或将 opset 20 转为 17 并设 `ir_version=8`。

`export.py` 加载前核对文件后缀与输入 SHA-256。脚本用三组固定随机输入比较归一化特征（`atol=2e-4`、`rtol=1e-4`），再将输出摘要写入 `onnx/manifest.json`。

<a id="calibration"></a>
## 校准数据

在 `$WORK_DIR` 中，从 [Market-1501](../evaluator/README_cn.md#dataset) 训练集选取 32 张不同的 JPEG 图（`--count` 默认值）。使用新的 `selected` 和 `calibration` 目录。

```bash
D="${MARKET1501_ROOT:?Set MARKET1501_ROOT to Market-1501-v15.09.15}"
mkdir selected || exit 1
count=0
for f in "$D"/bounding_box_train/*.jpg; do
  cp "$f" selected/ || exit 1
  count=$((count + 1))
  [ "$count" -eq 32 ] && break
done
test "$count" -eq 32 || exit 1
python3 "$SRC/prepare_calibration.py" --source selected --validation "$D" --output calibration --count 32
```

完整数据集包含 3,368 张查询图和含干扰项的 19,732 张图库图。脚本用这 23,100 张图的 SHA-256 排除校准集重叠，覆盖全部 19,281 张有效评测图。

| 输出 | 内容 |
| --- | --- |
| `calibration/x5/` | 无文件头的 float32 NCHW RGB `.bin`，值域 [0, 255] |
| `calibration/s/` | 除以 255 后的 float32 NCHW RGB `.npy` |
| `calibration/manifest.json` | 校准文件摘要、验证图数量和重叠数量 |

### 量化配置

- `input_type_rt: nv12`, `input_type_train: rgb`, `input_layout_train: NCHW`
- `norm_type: data_scale`, `scale_value: 0.003921568627451`, `cal_data_type: float32`
- `compile_mode: latency`, `debug: true`

常规配置为 `calibration_type: default` 和 `jobs: 1`。`yolo26m-reid-market` 改用 `calibration_type: max`、`max_percentile: 0.9999`，X5 用 `jobs: 1`，S 系列用 `jobs: 2`。

该变体在 Market-1501 上的 FP32 mAP 为 75.368%，降幅按未舍入值计算。使用 0.9999 后，各板卡降幅均低于 5 pp。

| 板卡 | 对比配置 | mAP | 降幅 (pp) | 0.9999 下的 mAP | 降幅 (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| X5 | max 1.0 | 61.624% | 13.743 | 71.163% | 4.205 |
| S100 | default 0.99995 | 70.092% | 5.275 | 70.589% | 4.778 |
| S100P | default 0.99995 | 70.092% | 5.275 | 70.589% | 4.778 |
| S600 | default 0.99995 | 70.022% | 5.346 | 70.580% | 4.788 |

<a id="compile"></a>
## 编译

在主机 `$WORK_DIR` 下执行。将工作目录与 `$SRC` 按原路径挂载到对应 OE 容器，选用 `output_model_file_prefix` 与目标模型匹配的 YAML。

```bash
X5=openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8-py310
S=ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0
oe() {
  image=$1
  shift
  docker run --rm --network none --shm-size=4g -v "$PWD:$PWD" -w "$PWD" -v "$SRC:$SRC:ro" "$image" "$@"
}
oe "$X5" hb_mapper makertbin --model-type onnx --config "$SRC/ptq_yamls/x5/yolo26n_reid_bayese_448x448_nv12.yaml"
oe "$S" hb_compile -c "$SRC/ptq_yamls/s/yolo26n_reid_nashe_448x448_nv12.yaml"
```

- Market-1501 版选择带 `_reid_market_` 的配置，如 `yolo26n_reid_market_bayese_448x448_nv12.yaml`。
- S100P 或 S600 将配置文件名中的 `nashe` 分别换成 `nashm` 或 `nashp`。

<a id="validation"></a>
## 检查编译产物

查看编译日志中的校准批次和警告，在 `$WORK_DIR` 检查两张 ONNX 图的输入输出。

```bash
python3 - <<'PYTHON'
import onnx
for path in ("onnx/yolo26n-reid_op11.onnx", "onnx/yolo26n-reid_op17.onnx"):
    model = onnx.load(path)
    onnx.checker.check_model(model)
    image, = model.graph.input
    output, = model.graph.output
    assert [d.dim_value for d in image.type.tensor_type.shape.dim] == [1, 3, 448, 448]
    assert [d.dim_value for d in output.type.tensor_type.shape.dim] == [1, 512]
PYTHON
```

按下节路径复制编译产物。在 X5 的 `samples/vision/yolo26_reid` 下查看模型信息，检查 512 维向量的模长是否为 1。

```bash
set -e
model=model/x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin
sha256sum "$model"
hrt_model_exec model_info --model_file "$model"
bash runtime/python/run.sh --target x5 --model-path "$model" --output result
python3 - <<'PYTHON'
import json, math
from pathlib import Path
embedding = json.loads(Path("result/embedding.json").read_text())
assert len(embedding) == 512
assert abs(math.sqrt(sum(v * v for v in embedding)) - 1.0) < 1e-9
PYTHON
```

再用[评测脚本](../evaluator/README_cn.md#command)计算检索精度并比对双语言结果，详见[各板卡参考数据](../evaluator/README_cn.md#reference-results)。

<a id="artifacts"></a>
## 产物路径

将 `$WORK_DIR/work/<prefix>/<prefix>.bin`（X5）或 `.hbm`（S 系列）复制到板端 [`model/<target>/`](../model/README_cn.md#local-paths)。另存时用 `--model-path` 指定文件。

<a id="known-gaps"></a>
## 补充准备

- 将上游源码版本、依赖包版本和权重 SHA-256 与导出清单一同保存。
- 在使用 `--network none` 启动 Docker 前，先载入对应的 OE 镜像。直接使用预编译模型可参阅[下载说明](../model/README_cn.md#preparation)。
