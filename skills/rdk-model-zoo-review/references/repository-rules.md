<!-- GENERATED from skills/_shared/repository-rules.md; edit source then run skills/tools/sync_references.py --apply. -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# Model Zoo 开发与评审规则索引

这不是第二套独立仓库标准。先读取目标版本规范，并为本次适用条款记录“来源路径/章节、作用域、是否强制、是否变更”。下表提炼已读取规范与真实交付风险；标为工程检查的项目用于发现缺陷，不能伪装成上游原文。

## 适用性

`required`：适用的明确强制条款或交付规格。`platform`：经过目标平台代码/文档验证的限制。`convention`：同类参考。`proposal`：尚未批准的新约定。只有前两类以及有实证的正确性问题可作为强制结论依据；惯例建议与强制缺陷分列。

规范中分类、分割、姿态输出接口尚有空缺时，不自行发明全仓唯一 tuple/dict；为本次实现写明接口并申请维护者确认。目标可能是 X5、S100/S100P/S600、X3 或 legacy；已发布交付线的模板和示例不能覆盖目标 ref 的实际交付。HBM、BIN 等后缀只按目标 metadata/README 解释，不按后缀批量推断平台或兼容性。明确类别要求优先于样例自行减少承诺：例如 robotics 规定双 runtime 时，不能仅写一句 Python-only 就豁免。

## 核心检查

| ID | 检查与适用范围 | 证据 |
|---|---|---|
| MZ-CTX-01 | 平台、模型变体、运行语言和目标 ref 相容；不将交付默认分支 `main`、集成线 `develop` 或历史交付线 `rdk_x5`/`rdk_s` 当成用户目标 | 用户约束、target 身份、README、Manifest、模型 metadata |
| MZ-TARGET-01 | 采用共享 helper 的 sample 经 `utils/py_utils/platforms.resolve_target` 解析板卡目标（`auto|x5|s100|s100p|s600`，注册表 `docs/release/platforms.json`），未知目标抛 `ValueError`，不硬编码平台字符串；每个 sample 支持的 target 以其 parser/manifest 为准，LLM 与专用 sample 使用其他 CLI；显式 `--target` 不是本机硬件证据，执行前用 `require_execution_target` 校验 | platforms.py、CLI `--target` 参数、模型绑定表 |
| MZ-LAYOUT-01 | 新增规范化 sample 按职责使用 conversion/evaluator/model/runtime/test_data；`samples/vision/*` 强制要求具备 `evaluator/` 目录（即使官方预编译模型无开源数据集精度脚本，仍须在 `evaluator/` 放置性能测速说明/脚本与完整板端基准表，不得跳过目录将性能表倒灌入根 README）；conversion 保存导出与编译配方，runtime 保存入口与模型实现；不无理由增加顶层目录 | 完整文件列表、目标目录规范、`--rule-set golden` |
| MZ-ENTRY-01 | 规范化 Python 入口为 `main.py` + `cli.py`（参数、发布模型选择、结果交付集中在 CLI），启动脚本 run.sh；模型实现按任务命名（`classify.py`、`detect.py`、`segment.py` 等）；C++ 入口 main.cc/main.cpp | 源码、脚本、CMake |
| MZ-PY-01 | 独立 Config 与 Model，参数/模型逻辑分离；具名模型类公开 `preprocess → infer → postprocess` 三阶段并由 `predict` 串联；旧拼写（`pre_process`/`forward`/`post_process`）只作为既有样例的兼容委托存在，不是新代码契约；历史 ref 按其自身 runtime 协议判断 | 模型源码、适用 Python 规范 |
| MZ-CLI-01 | Python argparse、kebab-case、合理默认、type/default/help；布尔 action 等语言特例按实际语义判断 | main.py、CLI 文档 |
| MZ-CPP-01 | 适用 C++ 规范要求构造函数建立可复用 Runtime（RAII 释放句柄/缓冲），薄入口 main.cpp 解析→构造具名模型→`predict`→保存；模型 API 抛异常、入口只做顶层 catch；公开阶段名 `preprocess`/`infer`/`postprocess`（LLM 引擎按实际流程命名）；CLI 选项与同 sample Python CLI 对齐；构建显式枚举支持目标，未识别取值报错 | 头文件、实现、main/cli、CMake |
| MZ-DET-01 | 检测 Python 返回 boxes float32 (N,4) 连续 xyxy、scores float32 (N,)、class_ids int64 (N,) 零基（空结果保持 dtype 与秩）；C++ 目标 Detection 约定；输出结构与 sample 声明的结果类型一致 | postprocess、边界测试 |
| MZ-DOC-01 | 公共 Python 类及 `preprocess`/`infer`/`postprocess`/`predict` 必须有结构化 Google-style docstring（含 `Args:`/`Returns:`/`Raises:` 与 shape/dtype/单位语义）；C++ 公共接口须有精炼 Doxygen；非平凡 Python/C++ 运行时文件（≥ 60 行）必须使用语义清晰变量名并包含步骤型英文行内注释（`#` / `//`），严禁零注释高度压缩代码 | 变更代码与文档、`--rule-set golden` |
| MZ-REUSE-01 | 新增 helper 前查 utils；复用时核对行为、shape、dtype，不能以“复用”引入语义回归 | 工具定义、全部受影响调用点 |
| MZ-ASSET-01 | 模型获取方式、默认路径、下载脚本和 Manifest 一致；manual 明确条件；可信哈希缺失如实披露 | model 文档/脚本、Manifest |
| MZ-CONV-01 | conversion 保留可复现导出、平台配置与工具环境；训练权重/大模型/日志不随意入库 | conversion 文件与说明 |
| MZ-EVAL-01 | evaluator 的指标、数据、模型阶段、阈值、计时边界和运行方式可识别 | evaluator、基线、日志 |
| MZ-INDEX-01 | sample 增删改名或平台能力变化同步目标分支已存在/明确要求的根及分类索引 | README 双语、清单、路径 |
| MZ-DOC-02 | 双语、run.sh/main 默认参数、输出目录和目录树语义一致；没有实现的不宣称支持 | 全链交叉对照 |
| MZ-SUP-01 | 发布资产（task/variant/size/input/board 与 Manifest 条目）与运行时覆盖分开判断：资产缺失不等于硬件或 runtime 不支持；manual/BSP/共用模型等显式路线按其条件算支持 | 完整 Manifest、download/模型准备映射、CLI 与构建守卫分支 |
| MZ-DOC-03 | 样例 README 必须遵循历史 `rdk_x5`/`rdk_s` 简洁工程师风格（统一标杆 `samples/vision/dstereo`）：`## 算法与来源` 须直观讲清任务背景、应用场景、算法特点与官方来源（不写文字墙，也不得过度压缩成干瘪的一句 I/O 描述）；短句列表优先、中文单段 ≤ 220 字 / 英文 ≤ 600 字符、根 README 禁止展开大型 benchmark 表（统一放 `evaluator/README*.md`）、严禁写入 AI 审计腔/四态标签/PR 验收过程叙述/重复负向拒绝清单；双语语义一致、句子完整、段落不重复 | 改动前后全文对照、源码/Manifest 证据、`--rule-set golden` |

## 技术正确性检查（工程检查，不自动等同格式规则）

图像检查 resize/letterbox 逆变换、RGB/BGR/NV12、归一化责任、量化/反量化、输出次序、NMS/阈值、类别标签。不要依据模型名就假定所有 YOLO 输出相同。

C++ 检查错误分支释放、等待完成前数据有效性、cache/同步操作、shape 与对齐元数据；不能无依据把某分支固定对齐字节数写成全平台常量。

音频检查采样率、声道、格式、分块/状态和 token 解码。多模型 pipeline 逐个绑定 encoder/decoder/tokenizer/host 模型的来源及输入输出。机器人/ACT/VLA 检查观测历史、关节次序、缩放、动作限幅和状态重置；离线数值一致不验证闭环稳定，不自动发送执行器指令。

公共工具变更通过 import/include/callsite 搜索扩大影响面，而不是只审改动文件。跨平台移动应检查源 ref 与目标 ref 差异；不能直接要求 X5、S100/S100P/S600、X3 或 legacy 实现等同维护源实现。

## README 与支持文档核对（仅适用于本次触及文档的改动或文档审计）

核对范围不停在改动行：sample 主 README 与受影响子 README、EN/CN 成对全文（prose、快速上手、示例代码与表格同优先级）、根/分类索引与全局目录表中同一模型的支持行，逐条对照目标 ref 的完整 Manifest、download/模型准备映射、CLI 与构建守卫。相邻未改动语句与修正后事实矛盾时一并列入范围；只使用已存在的索引，没有分类 README 且根 README 是唯一索引时不强制新建。记录 variant×size 覆盖结论及其来源（Manifest 行、代码映射或文档出处）。

措辞与风格规则适用于样例的用法、准备与 runtime 说明文档（标杆见 `samples/vision/dstereo/`）：面向板卡开发者写作，保持短段、列表和清晰表格；完整多板卡精度/性能大表统一归口到 `evaluator/README*.md`，根 README 仅做简明摘要与链接。严禁在用户 README 中夹带四态验证标签（`host-verified`/`board-verified`/`not-run`）、写作意图、PR 验收过程叙述（如“未虚构”“已移除”“新增转换已隔离”“已转换，未板测”“百图逐像素对照差异像素均为 0”“不代表视频流水线吞吐”）或跨层级重复罗列负向拒绝组合——这些内容只允许出现在 PR 描述与评审报告中。替换语句必须有目标 ref 的证据；比对改动前后的可执行代码块，命令变化要能说明理由。CHANGELOG/版本记录与明确要求的升级、兼容性指南按其自身用途评审，不套用此规则。

审阅覆盖分路计数：全文语义阅读、全文静态扫描、关键词筛查分别记录数量与路径，不把筛查报成全文审阅。CI 与 pack/契约结构校验不证明语义完整，也不是已执行 Agent 评测；结论只覆盖已审范围。执行记录留在仓库外，仓库内只保留可复用清单与评测定义。

## 文件与文档例外

不要用“一切生成文件都禁止”误报受维护的文档资源、必要小样本、金标或专用任务配置。大模型、缓存、编译目录、调试 dump、用户私有数据和临时报告不应混入 sample；具体例外须有职责说明。

没有分类 README，且根 README 是该分支唯一索引时，不强制新建分类 README。存在目录不证明功能完成；没有 C++ 不自动是缺陷，先确认该类别规则与交付承诺。相反，文档承诺 C++ 而代码缺失必须指出。

## 严重程度与置信度分开

`blocking`：明确不能运行、错误平台/产物、丢失数据、危险副作用、必需交付缺失或可证明的严重正确性问题。`major`：实质不完整、回归风险或违反适用维护规范。`minor`：不影响正确性的可读性或惯例改进。每条另列 `confirmed` 或 `needs-verification`；纯猜测不列为已确认阻塞。

历史问题不抹去，但与本次引入、回归、因修改而暴露的问题分列。未改动的历史注释不足不应淹没一个文档修复 PR。无交付规格时写 `No delivery specification available`，不把自己的偏好当成承诺。

## 来源

- [适用条款原文：目录、编码、任务、注释、文档](https://github.com/D-Robotics/rdk_model_zoo/blob/529aece791b8f6a21cf93a14e1caa3edbeb11995/docs/Model_Zoo_Repository_Guidelines.md)
- [现有 Review 的双轴与证据原则](https://github.com/maxma615/skills/blob/d45931b688722fd9895558cec860b6762a91c1d9/skills/rdk-model-zoo-demo-review/SKILL.md)

目标 ref 的 README、Manifest 和实际代码优先；不能因维护线或交付线所在分支而改变用户指定平台。规则 ID 是本包索引，不是上游已有规范编号。
