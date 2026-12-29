# Model Zoo 仓库规范

本文档定义 Model Zoo 仓库的目录组织、命名约定与通用编码规则。具体规范链接各专门文档，不在本文重复：

- [Runtime 代码规范](sample-standards/runtime-code.md)：main/cli/模型文件结构、阶段接口、公共 Runtime、可读性与注释要求
- [README 契约](sample-standards/readme-contract.md)：各级 README 必答内容、人类可读风格、反 AI 审计腔红线、双语配对与模板
- [模型示例架构](architecture/model-examples.md)：可读模型示例的当前形态

**标杆参考（Golden Reference）**：新增或重写 Sample 前，必须先对照历史 `rdk_x5` / `rdk_s` 的简洁工程师风格及统一仓库标杆样例 `samples/vision/dstereo/`（文档结构、目录分工、`evaluator/` 归位与中英文/代码注释密度）。

适用对象：仓库开发者、维护者与文档贡献者。

## 1. 仓库分层

X5 与 S（S100/S100P/S600）的 Sample 存放于 `samples/`。通过各 Sample 的
`--target` 或 `--platform` 选择板卡。自动识别依次读取
`/sys/class/boardinfo/soc_name`、socinfo 和 device-tree；无法识别时返回错误。

## 2. 目录组织

新增文件按功能属性放置到对应层级，不允许随意新增顶层目录或跨职责混放：

```text
.
├── CHANGELOG.md                           # 交付版本变化记录
├── LICENSE                                # Apache-2.0
├── README.md / README_cn.md               # 顶层项目说明（双语）
├── datasets/                              # 示例数据 + 数据集下载脚本
├── docs/
│   ├── release/                           # 发布数据：platforms.json（SoC 身份）+ {x5,s}/ 清单
│   ├── sample-standards/                  # README 契约、Runtime 代码规范与模板
│   ├── source_reference/                  # 源码参考文档构建（Doxygen+Sphinx）
│   ├── Model_Zoo_Repository_Guidelines.md # 本规范
│   ├── Python_API_User_Guide.md           # hbm_runtime Python 接口指引
│   └── UCP_User_Guide.md                  # libdnn/libucp 接口指引
├── samples/                               # 统一 sample
│   └── {vision,speech,robotics,llm,vla}/  # 每样本见下方 Sample 布局
├── utils/
│   ├── py_utils/                          # Python 公共工具
│   ├── c_utils/                           # C/C++ 公共工具
│   └── tools/                             # 编译、评测、目录发布与仓库检查工具
└── skills/                                # Agent Skills（独立版本线）
```

每个 sample 目录：

```text
samples/<领域>/<模型>/
├── model/                  # 编译后模型的获取、制品和板卡对应关系
├── conversion/             # 原始权重、导出和编译配方（官方闭源预编译制品除外）
├── runtime/{python,cpp}/   # 运行时实现
├── evaluator/              # 性能与精度评测脚本、指标定义、完整 benchmark 表格（vision 样例必需）
├── test_data/              # 可直接运行的输入示例与可视化参考图
└── tests/                  # Sample 的行为与数值回归
```

> **目录职责铁律**：所有 `samples/vision/*` 样例**必须**包含 `evaluator/` 目录。即使模型为官方预编译交付、没有开源数据集精度脚本，`evaluator/` 也必须承载板端延迟测速脚本/命令、复现步骤与完整多板卡性能表格，**禁止**省略 `evaluator/` 并将详细性能/精度大表倒灌进根 README。

## 3. 命名规范

- **Sample 目录**：小写字母与数字，与上游模型名对应（`resnet`、`yolov5`、
  `efficient_sam`）。多词用下划线（`paddle_ocr`、`yolo26_depth`）。
- **Python 源文件**：小写蛇形命名。入口 `main.py`；CLI 辅助 `cli.py`；模型文件按任务
  命名（`classify.py`、`detect.py`、`segment.py`、`policy.py` 等）。
- **C/C++ 源文件**：与现有平台指南一致；头文件 `.h`/`.hpp`，源文件 `.c`/`.cc`/`.cpp`。
- **测试**：`tests/test_<行为>.py`；数值回归命名描述所锁定的行为。
- **模型二进制**（`.bin`/`.hbm`/`.onnx`）不入库；`model/` 提供下载与校验。

## 4. 编码通用规则

- Python 遵循 PEP 8；C/C++ 遵循对应平台指南。公开类与核心阶段方法（`__init__`、`preprocess`、`infer`、`postprocess`、`predict`）必须编写结构化 Google-style docstring（包含 `Args:`、`Returns:`、`Raises:` 与 shape/dtype/坐标语义）；C++ 头文件使用简洁 Doxygen 注释（详见 [Runtime 代码规范 §8](sample-standards/runtime-code.md) 与 [C++ Runtime 规范 §7](sample-standards/cpp-runtime-code.md)）。
- **人类可读性优先**：使用语义清晰的变量名，禁止在业务逻辑中堆砌无意义的单字母缩写（如 `a`/`d`/`p`/`m`/`q`）；函数与逻辑段之间保留适当空行。
- **强制步骤注释**：非平凡的 Python/C++ 运行时源码（≥ 60 行）必须包含清晰的英文行内步骤注释（`#` / `//`），解释关键算法（如预处理、NV12 打包、反量化、解码、NMS/上采样融合、坐标还原）与平台硬件约束；禁止生成零注释的高度压缩代码。
- 板卡选择显式传递；`utils/py_utils/platforms.py` 负责身份识别，未知目标报错。
- 公共能力只维护一份：Python 在 `utils/py_utils/`，C/C++ 在 `utils/c_utils/`。
  公共库不依赖某个 Sample 的入口。
- 模型二进制、数据集产物不入库；下载通过 `model/` 中的脚本完成并带哈希校验。

## 5. 跨平台注意

- 涉及板卡的代码用平台抽象（`--target`/`--platform`、`platforms.py`），不硬编码 SoC 名。
- 模型制品的目录与文件名以 manifest（`docs/release/{x5,s}/models.yaml`）声明的
  路径为准，不自行约定制品目录。

## 6. 文档与行为检查

- 目录、命名与本规范一致；新 Sample 或重写 Sample 必须按 [README 契约](sample-standards/readme-contract.md) 编写人类可读的双语文档，并通过 `python3 utils/tools/sample_contract/check.py --sample <path> --rule-set golden --parser-mode import`（0 违规）。
- 新增或修改的代码通过对应 Sample `tests/` 中的主机测试。
- 测试覆盖输入输出格式、数值结果、错误处理与资源释放。
