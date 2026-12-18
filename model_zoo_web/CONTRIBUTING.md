# RDK Model Zoo Web 提交指南

本文说明如何把 `samples/` 中的模型接入 RDK Model Zoo Web，包括 SDK 官方预编译模型、文本
Demo 和完成正式验收的发布模型。

## 1. 适用范围

Model Zoo Web 只接收当前仓库 `samples/` 下维护的模型，不从历史
`platforms/` 目录导入模型、指标或下载地址。

提交对象按以下层级组织：

```text
模型来源 / 模型系列 / 任务 / 参数规模 / 芯片平台
```

组织规则：

- 不同模型系列分别建档，例如 YOLO11 和 YOLO26 分开。
- 不同任务分别建档，例如 detect、pose 和 segment 分开。
- 同一系列、同一任务的不同参数规模放在同一个 YAML 中，例如 n、s、m、l、x。
- 同一参数规模的不同芯片平台放在同一个 variant 中，例如 X5、S100 和 S600。
- 同一系列、同一任务共用一张封面图，不为每个参数规模或平台重复制作封面。

对应目录为：

```text
model_zoo_web/data/<domain>/<source>/<series>/<task>.yaml
```

例如：

```text
model_zoo_web/data/vision/ultralytics_yolo/yolo26/detect.yaml
```

## 2. 发布门槛

Gemma4 E2B/E4B 和 `samples/llm/oellm/model/artifacts.json` 登记的 32 个 SDK 官方
S600 文本、视觉语言、语音识别配置使用 `status: official`，不包含 VLA。
官方包必须完成匿名 HTTPS 全量下载、SHA256、ZIP CRC、文件清单与 HBM 目标规格核对。
清单分别在 `samples/llm/{gemma4,oellm}/model/manifests/<profile>.json`，Runtime 配置来自同版本 SDK。
原生 Sample 固定到已推送的完整提交；运行复用官方 `basic_sample` 或 `asr_demo`，SDK 源码、
头文件、库和可执行文件不随 Sample 分发。加速配置保留草稿模型、embedding 和 token 映射绑定。
上游 HF revision 未由官方包提供时保留 null，以 SDK 发布版本和完整包 SHA256 固定来源。
仅允许该合同指定的官方 S600 OSS ZIP 地址，不放宽其他模型的 Archive 下载约束。

官方性能从 `evaluator/official_benchmarks.json` 读取，保留来源、条件及内存统计口径。
网页可以展示官方单请求 TTFT、Decode 和运行内存；并发选择器仅列出已记录的单路。
Eagle3/DFlash 的生成速度保留官方区间，不能取上限作为单值；ASR 同时保留 RTF。
同一系列的各尺寸和加速配置共用该系列独立生成的示意封面，保存原图 SHA256 和生成记录，
不把示意图当作推理结果。模型许可逐配置核对，不从同系列其他尺寸继承不适用的许可。
本地 `board_results/<profile>.json` 保持 `not-run` 与 null；`artifact`、`accuracy`、
`performance`、`reports` 不承载本地发布证据。官方模型不计入本项目板测通过的 released 统计，
不制造 OE 报告、PPL、峰值内存或两路并发结果。

原 `status: demo` 合同仍供独立自转换文本 Sample 使用；demo 的板端数据保持为空。

模型必须满足以下条件后，才能将平台状态标记为 `released`：

- `samples/` 中存在可复现的转换、评测和板端运行入口。
- 已生成目标平台可部署模型，并上传到稳定的 OSS 或 Archive 路径。
- 已完成目标数据集全量精度测试，不使用少量图片结果代替正式精度。
- 已完成 Runtime 单路和 2 路并发测试。
- 已完成 C++ 端到端单路和 2 路流水线测试。
- 已记录输入合同、模型参数量、GFLOPs、Runtime 版本和测试环境。
- 已上传原始 OE HTML 报告，并提供可直接访问的 HTTPS URL。
- 已确认模型许可证名称和官方许可证页面。
- 已准备一张与任务匹配的 16:9 封面图。

缺少任一正式发布证据时，不应伪造数值、URL 或占位下载链接，也不应将状态标记为
`released`。

已公开制品的 `status: converted` 可以分别补充真实精度与性能，不必等待全部条件完成。
精度完成后保留浮点与板端数值、数据集和样本数，并用 `accuracy.acceptance` 记录
`execution: completed`、`status: pass|fail`、批次/job/基线、门槛修订、具体门槛和报告 URL。
`validation.accuracy` 对应 `passed|failed`，证据必须绑定同一制品 SHA。精度未达标也展示
实测数值和 fail 结论；未测项仍为 `not-run`。分类门槛分别检查 Top-1/Top-5 的绝对差值，
检测门槛同时检查 AP 绝对差值与保留率；比例值 0.10 表示 10 个百分点。
这些局部结果不将模型自动提升为 `released`，也不改写其它测试状态。

`board_smoke` 检查当前制品在目标板卡上的加载与执行。同一 SHA256 制品的全量板端
精度原始结果记录为 `backend: board`、`state: completed`，且实际与预期样本数一致时，
可用该执行记录将 `validation.board_smoke` 回填为 `passed`，并登记公开证据。
精度结论、原生入口支持和 C++ 等价性仍分别记录。

已测得有效性能数值、但验收证据尚未齐套的 `converted` 条目，可将对应
`validation.runtime_1/runtime_2/cpp_1/cpp_2` 写为 `measured`，附同一制品的公开测量记录。
该状态与 `passed` 分开；测量结果仍显示在详情页。缺失 BPU 频率的 E2E 记录必须保持
`bpu_frequency_mhz: null`，并标记 `measurement_status: measured`、
`environment_status: incomplete`。测量记录和待补信息保留在公开测评记录中。
模型详情页只展示指标与指标提示，不附加状态说明栏或批次报告入口。
`released` 仍要求所有板端检查通过及完整环境字段，不能用 `measured` 代替。

`cpp_1/cpp_2` 由 `measured` 改为 `passed` 前，须在目标板上用同一 SHA256 制品完成逐模型 C++
等价性检查，与板端 Python 原生路径的结果对照，结论与公开证据记入
`performance.review.equivalence_status`、`equivalence_url`。首批 208 项分类模型取 ImageNetV2
第 0、100、…、9900 号共 100 张图，要求 Top-1 100/100 一致、Top-5 集合至少 98/100 一致。
YOLOv5 原生检测取 COCO val2017 清单第 0、50、…、4950 号共 100 张图，类别相同、IoU ≥ 0.99 且分数差
≤ 1e-3 记为一致；分数 ≥ 0.25 的检测须双向全部一致，且全部参考检测一致率 ≥ 99%。
E2E 使用冻结评测协议的分数阈值、NMS 阈值和每图最多 100 个检测。
E2E 记录的 BPU/CPU 频率、governor 和温度须在每次运行前后从 sysfs 实际采样，不使用预检值代替。

已经进入 `main` / `develop` 的示例，在证据齐套之前可以先登记为 `registration: pending`。
登记只写能核对的身份、任务、示例路径和支持的板卡，并标明证据文件；性能、精度、
文件大小、下载地址、封面和转换报告留空。字段规则、任务代码和“待补”与“完整”的
界限见 [`skills/rdk-model-zoo-web-sample/SKILL.md`](../skills/rdk-model-zoo-web-sample/SKILL.md)。
待补条目会出现在发布预览里，卡片和详情标为“数据待补充”，不进入下载和报告校验。

## 3. 仓库与资产服务器边界

提交到 Git：

- `model_zoo_web/data/` 下的 YAML 元数据。
- 网页源代码、构建器、校验器和文档。
- 对网页固定公共资源的必要修改。

不提交到 Git：

- `.bin`、`.hbm`、`.onnx`、`.pt` 等模型制品。
- 完整 OE HTML、转换工作目录和转换日志。
- COCO、ImageNet 等数据集。
- `model_zoo_web/build/` 和 `model_zoo_web/dist/`。
- `node_modules/`、`__pycache__/` 和本地 workbench 文件。
- AccessKey、Secret、临时签名 URL 或其他凭据。

`status: official` 的 Gemma 和上述 OELLM 配置使用合同中固定的官方 OSS ZIP。
其他公开模型下载统一使用已核验的 Archive 地址；`released` 和 `converted` 条目都遵守
这一要求。迁移时先核对 Archive 文件大小与已登记 SHA-256，再修改下载地址。
构建器和网站发布校验只为上述已核验的官方合同接受指定 OSS 地址。发布清单和 OE 报告统一放在
Archive 的 Web 资产区，按平台、Sample 和模型文件名区分：

```text
rdk_model_zoo_web/
├── rdk_<platform>/<source>/
│   ├── <deployment-model>.bin|hbm
│   └── SHA256SUMS                  # 只登记本目录的模型
└── assets/rdk_<platform>/<source>/<model-stem>/
    ├── release.json                # 更新资产位置的派生清单
    ├── release.source.json         # 原始冻结清单，字节不变
    ├── oe_report.html              # 原始完整报告，字节不变
    ├── oe_report_data.json         # 与 Git 中的轻量 OE 数据一致
    └── SHA256SUMS                  # 模型和上述四文件，不含自身
```

对象路径中不加入日期、Git 提交或 OE 版本层级。构建日期、提交和工具链版本记录在
发布元数据中。

Workbench 的原始冻结发布包及历史 OSS 上传回执仍使用 `models/` 层级：
`https://rdk-model-zoo.oss-cn-beijing.aliyuncs.com/models/...`。
Archive 按服务器已有的板卡 / Sample 目录存放：
`https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_<platform>/<source>/<filename>`，
例如 `rdk_x5/osnet/osnet_x1_0_bayes_e_256x128_rgb.bin`。Archive 不增加 `models/`、
重复的来源/系列或任务/规格目录；任务与规格仍在 Catalog 字段和模型文件名中登记。
`model-stem` 为模型文件名去掉最后一个扩展名。所有附属链接必须指向同一个
`https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_<platform>/<source>/<model-stem>/`
目录。Git 的 `release/reports/` 保留轻量 OE 数据，供站点构建直接使用；公开副本字节一致。

派生 `release.json` 只改模型及附属文件的位置字段，并增加
`provenance.asset_publication` 记录原始清单与校验清单身份。原始状态、源码版本、
许可证和实测结果不变；原始清单完整保存在 `release.source.json`。
校验时将模型与四个附属文件下载到同一个本地目录，再执行 `sha256sum -c SHA256SUMS`。
不要在服务器 assets 目录里假设旁边有模型文件。

迁移期间保留仍被线上引用的 OSS 对象。历史 OSS 同目录清单仍可读取，新登记采用
Archive assets 布局；Archive 模型目录不再存放 release/OE。首次上传不覆盖内容不同的同名文件；登记前须
完整回读校验，并通过匿名 HTTPS 下载核对字节数和 SHA-256。上传不代表 Git 或网站部署已获授权。

## 4. Catalog YAML

新模型应复制现有记录作为起点，例如
[`data/vision/ultralytics_yolo/yolo26/detect.yaml`](data/vision/ultralytics_yolo/yolo26/detect.yaml)。

基础结构如下，省略号必须替换为真实数据，不能原样提交：

```yaml
schema_version: 1
id: <source>/<series>/<task>
name: <display name>
domain: vision
source: <sample source>
provider: <upstream provider>
family: <series>
task: <task>
description:
  zh: <只描述模型架构特点>
  en: <architecture-only description>
license:
  name: <license name>
  url: <official HTTPS license page>
sample_path: samples/<path>

variants:
  - size: <n|s|m|l|x|other>
    model:
      parameter_count: <integer>
      gflops: <number>
    input:
      width: 640
      height: 640
      source:
        format: rgb
        dtype: float32
        layout: NCHW
        shape: [1, 3, 640, 640]
        scale: 0.003921568627451
    platforms:
      - platform: x5
        status: released
        released_at: YYYY-MM-DD
        artifact:
          format: bin
          march: bayes-e
          runtime_input: nv12
          url: https://rdk-model-zoo.oss-cn-beijing.aliyuncs.com/models/<source>/<series>/<task>/<size>/<platform>/<file>.bin
          release_manifest_url: <archive-assets-directory>/release.json
          checksums_url: <archive-assets-directory>/SHA256SUMS
          size_bytes: <integer>
          sha256: <64 lowercase hexadecimal characters>
        reports:
          oe_conversion_url: <archive-assets-directory>/oe_report.html
          oe_data_url: <archive-assets-directory>/oe_report_data.json
        accuracy:
          dataset: <dataset name>
          task: <evaluation task>
          images: <evaluated image count>
          float_onnx:
            label: <exact baseline identity>
            map_50_95: <number>
            map_50: <number>
            map_75: <number>
          runtime:
            map_50_95: <number>
            map_50: <number>
            map_75: <number>
        performance:
          tool: hrt_model_exec perf
          implementation: native_cpp_cli
          timing_scope: model_runtime
          thread_semantics: runtime_submission_concurrency
          core_id: 1
          warmup_frames_per_condition: 20
          runs_per_condition: 3
          frames_per_run: 200
          stages:
            preprocess: not_measured
            runtime: measured
            postprocess: not_measured
            end_to_end: not_measured
          measurements:
            - threads: 1
              average_latency_ms: <number>
              observed_min_latency_ms: <number>
              observed_max_latency_ms: <number>
              aggregate_fps: <number>
            - threads: 2
              average_latency_ms: <number>
              observed_min_latency_ms: <number>
              observed_max_latency_ms: <number>
              aggregate_fps: <number>
          end_to_end:
            - <single-stream C++ result>
            - <two-stream C++ result>
        provenance:
          repository_commit: <full commit SHA>
          build_id: <release build identity>
```

字段要求：

- `id` 必须等于 `<source>/<family>/<task>`。
- YAML 路径必须与 `domain/source/family/task` 完全对应。
- 待补记录的 `sample_path`、子模块类型和所有证据路径必须在该记录的
  `sample_revision` 中存在，不以本地文件或当前 `develop` 代替。
  Web 分支不必携带这些源码；本地 Git 对象库必须包含所引用的提交。
  现有未填写 `sample_revision` 的完整记录仍先检查本地目录，缺少时可使用
  `MODEL_ZOO_SAMPLE_REF` 指定的 Git 引用。
- 完整记录也可用 `sample_revision` 固定原生样例提交；设置后只检查该提交中的
  Sample，并将示例源码链接固定到该提交，不回退到工作树或全局参考分支。
- 中文和英文描述只说明架构特点，不写板端性能、宣传语或下载说明。
- `license.url` 必须是官方 HTTPS 页面。
- 待补记录的 `license.scope: sample-code` 仅表示示例代码许可，网页单独展示，
  不作为模型许可。未知的模型许可保持“未声明”。
- `upstream` 只保留仓库、论文和模型卡链接；仓库地址去掉 `.git` 后去重。
  不把权重或压缩包下载标成仓库；不同版本或语言的链接使用可区分的名称。
- Source 输入和 Runtime 输入必须分开记录，例如 `NCHW float32 RGB` 与
  `NV12 runtime` 不能混写成一个输入格式。
- 模型参数量使用整数，GFLOPs 使用对应输入尺寸下的真实值。
- OSS 或 Archive URL 必须是无查询参数的稳定 HTTPS 地址。
- Web 构建不会下载模型重新计算 SHA256；Catalog 中的 SHA256 用于制品身份和
  OE 数据关联，只做格式与一致性检查，且不会显示在网页上。
- `released_at` 使用实际发布日期，不填写未来日期。

## 5. 精度与性能口径

### 精度

- 明确数据集、任务和完整评测图片数量。
- 同时记录浮点基线和板端 Runtime 结果。
- 浮点基线必须说明真实模型阶段，例如导出的 FP32 ONNX，不能笼统写成原模型。
- COCO Detect 至少记录 mAP50-95、mAP50 和 mAP75。
- `accuracy-metrics.json` 是 Catalog 校验、预览序列化和详情页标签共用的任务指标表；精度统一用 `[0, 1]` 比例记录。
- 浮点评测和板端评测 receipt 到 Web `accuracy` 字段的映射如下；存在有效同集对比证据时，分别填入 `float_onnx` 与 `runtime`，不从单独的板端结果推导浮点值：

  | 任务 | receipt 指标 | Web 字段 |
  | --- | --- | --- |
  | Cls | `top1`、`top5` | `top1`、`top5` |
  | Seg | `bbox/AP`、`segm/AP` | `box_ap`、`mask_ap` |
  | Pose | `keypoints/AP` | `keypoints_ap` |
  | OBB | `mAP50` | `map_50` |
  | SemSeg | `miou`、`pixel_accuracy` | `miou`、`pixel_accuracy` |
  | 文字识别 | `exact_accuracy`、`casefold_accuracy` | `exact_accuracy`、`casefold_accuracy` |
  | 图文双向检索 | `image_to_text_recall_{1,5,10}`、`text_to_image_recall_{1,5,10}` | 同左，展开为六项 |
  | FastSAM | `mask_ap`、`mask_ar100` | `mask_ap`、`mask_ar100` |
  | S3D | `metrics/ap3d_50`、`metrics/ap3d_70` | `ap3d_50`、`ap3d_70` |
  | Scene Text | `map_50`、`map_50_95` | `map_50`、`map_50_95` |
  | ReID | `rank1`、`map` | `rank1`、`map` |

- `similarity` 使用 `COCO captions val2017`，`evaluation_scope` 为 `coco_val2017_5000_images_25014_captions`。以 5,000 张图像及 25,014 条描述分别作为查询，在另一侧完整集合计算 R@1、R@5、R@10。浮点与板端必须使用相同图像、标注、文本编码器与词表，并记录两侧编码器摘要。填表时将评测器的 `image_to_text.recall_1` 等嵌套字段展开为 `image_to_text_recall_1` 等六个比值。
- `ocr-rec` 使用 `IIIT5K` 测试集全部 3,000 张单词裁剪图，`evaluation_scope` 为 `iiit5k_test_3000_lexicon_free`。禁用词典纠错。整词完全一致和仅做 Unicode casefold 后一致的准确率均为 0 到 1 的比值，保留空格和标点。检测、裁剪和整图 OCR 精度另计。
- `mask-proposals` 记录 FastSAM 无提示模式的类别无关掩码评测。使用 `COCO val2017` 全部 5,000 张图像，`evaluation_scope` 为 `coco_val2017_class_agnostic_masks_top100`。浮点与板端均使用 `useCats=0`、置信度阈值 0.25、NMS IoU 0.7，每张图最多保留 100 个掩码。记录掩码 AP 和 AR@100，均为 0 到 1 的比值。
- `s3d` 使用 `kitti-stereo-chen` 的本地 Chen test 划分（3,769 对图像，`images` 按图像对填写 3769），`evaluation_scope` 为 `kitti_chen_test_3769_r40_moderate`。记录 Moderate 难度、R40、三维旋转框 IoU 为 0.50 和 0.70 的跨类别平均 AP。浮点与板端须使用一致的左右图、标定、深度采样值和评测配置。不得用单类结果、加权 AP、二维框或 BEV 指标替代，也不得标为 KITTI 官方测试榜成绩。
- `scene-text` 使用 `COCO-Text + HierText val`，包含 4,927 张 COCO-Text 和 1,724 张 HierText 图像，`images` 填写 6651。`evaluation_scope` 为 `scene_text_val_6651_probiou`。仅记录单类旋转文字框的 ProbIoU AP，文字识别准确率和 Hmean 需单独评测。
- OBB 的 `dataset` 记为 `DOTA val`，`evaluation_scope` 必须是 `local_dota_val_single_scale`；评测范围保留在数据中供审计，详情页不展示该范围说明，不得标成官方 test 结果。
- 网页中的精度说明必须能追溯到评测命令和输出文件。
- OSNet 的 ReID 使用 Market1501 单查询、L2 归一化、平方欧氏距离且无重排的完整评测；
  `evaluation_scope` 为 `market1501_single_query_l2_no_rerank`。检索 mAP 与检测 AP 使用各自字段。

### Runtime 性能

- `threads` 表示 Runtime 提交并发数，不表示 OpenCV 或 CPU 前处理线程数。
- 至少提交单线程和 2 线程条件。
- Runtime 延迟只展示模型执行时间时，前处理、后处理和端到端必须标记为
  `not_measured`。
- 不得把 `hrt_model_exec perf` 的 Runtime 延迟冒充端到端延迟。

### C++ 端到端性能

- 端到端范围从内存中的已解码图像开始，到应用可用检测结果结束。
- 文件读取、图片解码、绘图和结果落盘不计入端到端时间。
- 分别记录 preprocess、runtime、postprocess 和 end-to-end。
- 每项记录 mean、p50、p95、min 和 max。
- 单路和 2 路流水线分别记录，2 路吞吐量按总完成帧数与共同墙钟时间计算。
- `runtime_submission_threads` 必须与 `pipeline_streams` 一致。
- 使用原生 CPU worker 的流水线填写 `cpu_backend: native`、`cpu_thread_policy: fixed`
  和等于流数的 `cpu_worker_threads`，不填写 OpenCV 线程数；现有 OpenCV 流水线保持原字段。
- 最大性能测试使用全部在线 CPU 线程，并记录 OpenCV 线程数、CPU governor、
  CPU 频率和 BPU 频率。

## 6. 封面与 OE 报告输入

网页发布构建通过一个审核后的输入清单引入封面和结构化 OE 数据：

```json
{
  "schema_version": 1,
  "models": {
    "<source>/<series>/<task>": {
      "cover": "results/<cover>.png"
    }
  },
  "releases": {
    "<source>/<series>/<task>/<size>/<platform>": {
      "oe_data": "runs/<release>/oe_report_data.json"
    }
  }
}
```

相对路径以输入清单所在目录为基准。

封面要求：

- 发布产物只使用站内相对路径，不热链远程图片。待补记录没有审核后的
  `hero_visual` 时统一使用中性 SVG，占位图不表示已有推理结果。
- 16:9，主体清楚，适合网页横向卡片和详情页。
- 同一模型系列和任务共用一张封面。
- 图片应直接体现任务，不使用纯装饰性背景代替模型结果。
- 如果封面展示检测框、分割结果或关键点，叠加结果必须来自真实推理。
- 检测框、标签和置信度样式保持简洁，并确保中英文界面均不遮挡主体。

OE 报告要求：

- 原始 `oe_report.html` 存放在 OSS，通过新页面打开，不提交到 Git。
- 结构化 `oe_report_data.json` 可作为发布构建输入，用于站内报告展示。
- 结构化报告中的制品身份必须与 Catalog 中的平台制品一致。
- 不使用空链接、`#` 或伪造报告页面。

## 7. 本地构建与验证

首次准备环境：

```bash
python3 -m pip install -r model_zoo_web/requirements.txt
npm ci --prefix model_zoo_web
export MODEL_ZOO_SAMPLE_REF=7a97c1780b0cfa131ff0007d662e255e5e41c12e
```

待补记录按各自的 `sample_revision` 校验。Web 检出缺少现有完整记录的源码时，
`check` 和 `build:release` 仍需上面的 `MODEL_ZOO_SAMPLE_REF`；CI 和 Pages 使用同一
不可变提交作为这些未填写 `sample_revision` 的完整记录的备用来源。
浅克隆先执行 `git fetch --unshallow`；如果仍缺少某个记录引用的提交，执行
`git fetch --no-tags origin <sample_revision>` 获取该完整 SHA。构建不会自动联网。

验证网页空壳和 Catalog：

```bash
npm --prefix model_zoo_web run check
```

生成正式预览并验证。默认使用仓库中的
`model_zoo_web/release/inputs.json`：

```bash
npm --prefix model_zoo_web run build:release

npm --prefix model_zoo_web run check:release
```

本地审核其他输入清单时，可以使用 `MODEL_ZOO_INPUTS` 覆盖默认路径。

本地查看：

```bash
python3 -m http.server 4173 --directory model_zoo_web/dist
```

访问 `http://127.0.0.1:4173/`。

提交前还应手工检查：

- 中文和英文界面都没有混入另一种语言。
- 首页卡片和详情页名称、描述、芯片和任务一致。
- Get Model 先选择芯片，再选择模型类型，下载地址指向正确制品。
- Model files 只显示可部署模型，不显示转换中间 ONNX 或 PT 文件。
- 网页不显示 SHA256，但能显示文件名、大小和下载操作。
- 许可证名称和链接正确。
- Runtime 与端到端指标口径清楚，单路和 2 路数据没有混淆。
- OE 报告入口可用，并在新页面打开原始报告。
- 桌面和移动端没有文字溢出、控件遮挡或异常换行。

## 8. GitHub Pages 发布

CI 和 Pages workflow 与网页源码一起维护在 `model_zoo_web` 分支：

- 普通 push 和相关 PR 只执行完整构建与验证，不发布网站。
- 只有符合 `web-vMAJOR.MINOR.PATCH` 的 Tag 才会部署 Pages。
- Tag 指向的提交必须属于远端 `model_zoo_web` 分支。
- Pages 上传目录固定为 `model_zoo_web/dist`。

首次发布前，由仓库管理员在 `Settings > Pages` 中将发布源设置为
`GitHub Actions`，并确认 `github-pages` environment 允许 `web-v*` Tag。

发布时先推送分支，再创建带注释的 Tag：

```bash
git push upstream model_zoo_web
git tag -a web-v1.0.0 -m "RDK Model Zoo Web v1.0.0"
git push upstream web-v1.0.0
```

现有旧 Pages workflow 如果仍处于启用状态，后续运行可能重新覆盖站点。切换到新
Web 后应在仓库设置中禁用旧 workflow，或将其改为不再执行 Pages 部署。

## 9. Git 提交规范

每个提交只处理一个逻辑部分。不要把模型元数据、网页重构和无关 sample 修改混在
同一个提交中。

推荐顺序：

```text
feat(sample): add <model> conversion and runtime support
feat(web): publish <model> metadata and benchmark results
fix(web): correct <model> presentation or release metadata
docs(web): update model submission guidance
```

不要提交 `build/` 或 `dist/`。提交前执行：

```bash
git diff --check
git status --short
```

## 10. Pull Request Checklist

PR 描述中复制并完成以下清单：

```markdown
## Model Zoo Web submission

- [ ] 模型来自当前仓库 `samples/`，未读取历史 `platforms/` 数据
- [ ] YAML 路径、模型 ID、系列和任务一致
- [ ] 不同参数规模和平台已合并到正确的 task record
- [ ] 模型描述仅说明架构特点，包含中英文
- [ ] 许可证名称和官方页面已确认
- [ ] 部署模型、release.json、SHA256SUMS 和 OE HTML 已上传 OSS
- [ ] OSS URL 为稳定 HTTPS 地址且可直接访问
- [ ] 已完成全量数据集精度评测
- [ ] 已提供 Runtime 单线程和 2 线程结果
- [ ] 已提供 C++ 端到端单路和 2 路结果
- [ ] 封面为 16:9，同系列同任务共用，结果来自真实推理
- [ ] `npm --prefix model_zoo_web run check` 通过
- [ ] release preview 构建和 `check:release` 通过
- [ ] 页面资源使用相对路径，可部署到 GitHub Pages 项目子路径
- [ ] 已人工检查中文、英文、桌面端和移动端
- [ ] PR 未包含模型制品、OE HTML、数据集、凭据或生成目录
```

## YOLO26 task-b8 候选预览

冻结的 `candidate-staging/yolo26-task-b8-audit-*` 快照保存 Cls、Seg、Pose、OBB 在 S600、S100P、S100 上的 60 条数据。技术筛选通过的记录进入独立混合预览；它们不属于 `data/`，也不进入正式 `release/inputs.json`。模型状态仍为 `candidate`，不会因此通过正式发布门禁。

Web 精度字段映射如下：

| 回执字段 | Web 字段 |
| --- | --- |
| Cls `top1`, `top5` | `top1`, `top5` |
| Seg `bbox/AP`, `segm/AP` | `box_ap`, `mask_ap` |
| Pose `keypoints/AP` | `keypoints_ap` |
| OBB `mAP50` | `map_50` |

Cls、Seg、Pose、OBB 有同一评测集上的 Float ONNX 与板端结果，预览以 `float`、`quantized` 两组记录成对展示，数值逐项对应冻结 catalog 与有效的比较回执。各任务分别使用 RGB float32 与板端 NV12 流程，差值是端到端差异，不能当作纯量化损失。OBB 指标限定为本地 DOTA-v1 val 单尺度 458 张图，不代表官方 DOTA test 结果。

预览下载校验支持两份独立清单：现有 `release/preview-downloads/yolo26-cls-seg-20260930.json` 覆盖 30 个 Cls/Seg HBM；`release/preview-downloads/yolo26-pose-obb-20260930.json` 仅在 26 个技术筛选通过的 Pose/OBB HBM 完成真实上传并生成回执后才会生效。每项都绑定 catalog 文件名、格式、字节数、SHA-256，以及 `upload_object.py` 生成的公开 OSS 上传回执；构建和校验器会核对清单、冻结审计、快照、所选 release ID 和回执。4 个精度异常排除项不进入清单、不提供下载。目前仅有前一份清单时，预览总下载数为 70（40 个原有 Detect + 30 个 Cls/Seg）；两份都验证后为 96。下载叠加不改变正式发布状态；人工精度复核、正式发布批准和其他候选发布门禁仍按原状态保留。

冻结候选快照中的四张 WebP 是 AI 生成的任务示意图，`release/assets/yolo26-task-banners.json` 保留原生成 prompt 和文件摘要。当前网页通过独立的 `release/assets/yolo26-real-task-banners.json` 使用清洁底图上的真实 YOLO26x 浮点推理标注：Cls 展示实际分类概率，Seg 展示实际掩码与轮廓，Pose 展示实际关键点与骨架，OBB 展示实际旋转框。`scripts/task-banner-assets.mjs` 核对权重摘要与 catalog，以及底图、原始预测、推理记录和封面摘要；不修改冻结快照。中英文描述由 `release/presentation-overrides.json` 提供。

刷新候选快照：

```bash
python3 model_zoo_web/scripts/stage_yolo26_task_b8.py
```

混合预览的一键构建入口（原 `build:mixed-technical-preview`）未随仓库提交，已从 `package.json` 移除；补回脚本前，需分别运行 `scripts/merge_technical_passed_preview.mjs`、`scripts/validate_technical_passed_preview.mjs` 与 `scripts/promote_technical_passed_preview.mjs`，并显式指定不可变快照、权威审计和评审矩阵路径。构建先写入 `model_zoo_web/.dist-candidates-passed-next/` 并验证；只有显式执行 promote 才替换 `dist-candidates-passed/`。正常 `build:preview` 与 `build:release` 仍读取活动 catalog 和正式 `release/inputs.json`。

## 本地未发布模型草稿

新模型尚未上传 OSS 时，可以把本地草稿叠加到正式目录上预览：

```bash
npm --prefix model_zoo_web run build:catalog
node model_zoo_web/scripts/generate-preview.mjs --local-candidate /absolute/path/to/draft
```

构建器先读取正式 `build/catalog.json` 与 `release/inputs.json`，再加入草稿模型；
草稿模型 id 与正式模型重复时直接失败。该模式不能与 `--candidates`、
`--technical-passed` 或快照参数同时使用。

草稿目录包含 `catalog.json`（`source: local-candidate`、`status: candidate`，
平台条目也为 `candidate`）及 `inputs.json`。Catalog 使用本页相同的 model、
input、accuracy、performance 字段，不填写尚不存在的公开下载 URL；
`artifact.local_path` 指向本地制品。`inputs.json` 中的相对路径以草稿目录为基准：

- `models.<id>.cover`：封面。
- `releases.<source/family/task/size/platform>.oe_data`：由 workbench
  `scripts/extract_oe_report.py` 生成的结构化 OE 数据，页面显示“查看转换详情”；
  其 `provenance.artifact_sha256` 必须与 catalog 制品一致。
- 仅有原始 HTML 时可改用 `oe_html`、`oe_html_sha256` 与 `artifact_sha256`，
  页面退回原始 “OE 转换报告” 链接。

草稿模型的“模型仓库”“运行文档”“模型转换”链接指向上游 develop 分支已有的
`sample_path`，不代表草稿源码已合入。构建器核验 `artifact.local_path` 的
SHA256 与大小后，将制品复制到 `dist-local-candidate/downloads/<id>/`，供预览中的
“获取模型”下载；这不是公开发布地址。

输出仅位于被忽略的 `model_zoo_web/dist-local-candidate/`，不能用于发布门禁的替代证明。
模型制品、完整报告、评测数据和输入清单继续保存在仓库外 workbench。


## 可下载、板端待测的转换产物

`status: converted` 沿用 Workbench Guide 第 11 节：固定来源与完整哈希，
通过浮点图对照、模型校验和真实编译，核对部署输入输出后，可先上传模型。
板端精度、Runtime 1/2 和 C++ 1/2 均单独记为 `not-run`，不套用历史数据。
各产物的平台条目可保留自己的 `license.scope: model`；新增权重不能改写
已有产物许可。官方直链权重没有 Git revision 时，以完整 `sha256:<digest>`
标识不可变版本，并保留来源与原始许可。

模型仍在 `rdk_<platform>/<source>/`；五份附属文件在
`assets/rdk_<platform>/<source>/<model-stem>/vN/`。多个 BPU 子图的原始 HTML
用 `scripts/bundle_oe_html.py` 逐份保留并嵌入报告；全部子图的 JSON 与模型
SHA 必须一致。上传和匿名回读完成后，使用 `register_converted.py` 登记
独立规格；普通推理继续使用 Sample 原生下载和 Runtime 命令。

SAM 的 encoder/decoder、Faster R-CNN 的 PartA/PartB 必须作为完整
`.tar.gz` 部署包登记。包内保留全部 HBM、部署描述、每组件原始 OE HTML/JSON、
原始串联主机对照报告、许可和原生命令；每件 HBM 仍有独立的公开下载地址。
`component_package.py` 在 staging 前检查成员字节、完整角色集、各自
ONNX/config/ABI 与报告身份，以及实际串联对照的权重和全部 ONNX。
上传并匿名回读整包和所有组件后才登记。组合流水线未测的延迟、FPS 保持空值，
不累加各组件编译估算填入板端性能。详细步骤见 Workbench Guide v2.14 第 11.8 节。
