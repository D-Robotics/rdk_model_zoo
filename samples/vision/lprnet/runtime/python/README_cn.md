[English](README.md) | 简体中文

# LPRNet Python 运行时

<a id="overview"></a>
## Python 推理

使用 LPRNet 从已准备的 float32 输入张量解码车牌文本。

<a id="directory"></a>
## 目录结构

```text
python/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── lprnet.py  # 模型初始化与推理阶段
├── cli.py  # 参数、预览与结果输出
├── spec.py  # 按板卡和资产 ID 选择清单模型
├── main.py  # 命令行入口：构造模型并调用 predict
└── run.sh  # 运行示例
```

从 [main.py](main.py) 开始：入口构造 `LPRNetRecognizer` 并调用 `predict`。[lprnet.py](lprnet.py) 实现模型初始化及推理阶段；[spec.py](spec.py) 选择模型，[cli.py](cli.py) 负责参数和结果输出。模型初始化会加载 Runtime，应用可复用同一个实例执行多次预测。

<a id="environment"></a>
## 环境

板端需安装 Python 3、NumPy 和匹配的 `hbm_runtime`。在主机上使用 `--list-models` 查看清单，或为 `--dry-run` 指定板卡。X5 的 `lpr.bin` 接收 float32 `(1,3,24,94)` 输入，输出 float32 `(1,68,18,1)` 分数。若元数据声明输出为 `(1,68,18)`，接口也可按该形状处理。

<a id="usage"></a>
## 使用

显式准备好 `model/lpr.bin` 后，在仓库根目录运行：

```bash
python3 -m samples.vision.lprnet.runtime.python.main --target x5
```

成功判断为退出码 `0` 且打印含 `plate` 的 JSON。无额外参数时输入默认绝对路径为 `samples/vision/lprnet/test_data/test_input.dat`。`bash samples/vision/lprnet/runtime/python/run.sh --target x5` 等价。

<a id="parameters"></a>
## 参数

| 选项 | 默认值 | 含义 |
|---|---|---|
| `--target` | `auto` | 自动识别 X5、S100、S100P 或 S600。使用 `--list-models` 时，`auto` 列出所有板卡的模型，无需检测本机。 |
| `--asset-id` | `null` | 目标板卡对应的完整清单 ID，指定外部模型路径时必填 |
| `--model-path` | `null` | 已存在模型路径；不下载 |
| `--test-bin` | `samples/vision/lprnet/test_data/test_input.dat` | 预打包 float32 输入 |
| `--priority` | `5` | 运行时调度优先级 |
| `--bpu-cores` | `[0]` | 一个或多个 BPU 核索引 |
| `--list-models` | `false` | 不加载 SDK，打印清单制品 |
| `--dry-run` | `false` | 不加载 SDK 或模型，打印模型绑定契约 |

`--list-models` 与 `--dry-run` 互斥。用户或运行时错误返回 `2`。

<a id="results"></a>
## 结果

CLI 打印 `target`、完整 `asset_id` 和 `plate`。`LPRNetRecognizer.postprocess` 返回 Python `str`，先只移除绑定布局的单元素轴——发布版制品为 `(1,68,18,1)`——得到源 `(68,18)` CTC 载荷，再对 18 个时间步做 argmax、连续重复删除和 blank 索引 `67` 删除。raw logits 保持 float32，不做 softmax。

<a id="integration-example"></a>
## 集成示例

模型文件和随源输入存在后，下面示例定义所有变量并显式执行与 `predict` 相同的三阶段：

```python
from pathlib import Path
from samples.vision.lprnet.runtime.python.cli import resolve_selection
from samples.vision.lprnet.runtime.python.lprnet import LPRNetRecognizer

target = "x5"
asset_id = "x5:lprnet:lpr.bin"
model_path = Path("samples/vision/lprnet/model/lpr.bin")
test_bin = Path("samples/vision/lprnet/test_data/test_input.dat")
selection = resolve_selection(target, asset_id=asset_id, model_path=model_path)
task = LPRNetRecognizer(selection)
prepared = task.preprocess(test_bin)
raw_logits = task.infer(prepared.tensors)
plate = task.postprocess(raw_logits)
assert plate == task.predict(test_bin)
print(plate)
```

<a id="stage-io"></a>
## 三阶段 I/O

- `preprocess(test_bin)` 精确读取 `1*3*24*94` 个 float32 值，返回含 `tensors, context` 的 `PreparedInput`，只有一个 NCHW 张量，不做图像变换。
- `infer(tensors)` 校验绑定的名称、形状、数据类型，调用选定模型并返回独立持有的 raw float32 数组，形状为绑定的完整原生形状——发布版 `lpr.bin` 为 `(1,68,18,1)`；每次调用都必须与绑定形状严格一致。
- `postprocess(raw)` 只移除绑定原生 logits 的单元素轴（绝不 reshape 或重排轴），然后执行源 CTC 风格解码并返回 `str`。
- `predict(test_bin)` 串联三个阶段；上下文是该次输入路径，不写入可被下一次调用覆盖的 task 字段。

<a id="troubleshooting"></a>
## 故障排查

- 使用 `--model-path` 时，请通过 `--list-models` 查找对应的 `--asset-id`。历史 X5 模型使用 `x5:lprnet:lpr.bin`。
- 缺失或尺寸错误的 `.dat` 会在 SDK 执行前报错。
- 输入/输出名称、形状或数据类型与元数据不符时模型绑定失败，请检查对应模型的输入输出协议。
- 输出元数据形状不在 `(1,68,18,1)`/`(1,68,18)` 之内——例如 `(1,18,68,1)` 或 `(1,68,18,2)`——绑定失败；运行时输出的形状与绑定形状漂移时在解码前报错。
