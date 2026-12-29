[English](README.md) | 简体中文

# LaneNet C++ 推理

本入口基于 DNN/UCP 实现，输出嵌入特征图与车道二值标签。`segment` 模块负责模型生命周期、张量契约及前处理、推理、解析三阶段；CLI 模块负责渲染与报告输出。**不执行**实例聚类或曲线拟合。

<a id="overview"></a>
## C++ 推理

本目录提供C++ 推理所需的程序与操作说明。

<a id="directory"></a>
## 目录结构

```text
cpp/
├── inc/
│   ├── segment.hpp  # LaneNet 模型类、张量契约与各阶段独立持有的数据类型
│   └── cli.hpp      # CLI 选项、NPY/JSON 序列化与产物写出
├── src/
│   ├── segment.cpp  # 运行时生命周期、张量绑定及 preprocess/infer/postprocess
│   ├── cli.cpp      # 参数解析、图像读取、可视化与报告写出
│   └── main.cpp     # 入口：解析选项、predict、保存结果
├── CMakeLists.txt   # 构建（C++17，显式 RDK_TARGET S100 门禁）
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── launcher.py  # Python 脚本
└── run.sh  # 运行示例
```

<a id="supported-boards"></a>
## 支持的板卡

| 目标 | 已发布契约 | 运行支持 |
| --- | --- | --- |
| S100 | `s:lanenet:s100/lanenet256x512.hbm` | supported |
| S100P / S600 / X5 | 本示例无对应资产 | 显式拒绝，不回退至 S100 |

启动器与原生资源管理器均在调用 SDK 前检查板卡身份，启动器还会在构建前检查。`--dry-run` 和 `--list-models` 不需要板卡或 SDK。`auto` 解析到唯一已发布的 S100 契约；实际运行还需本机满足 S100 身份与 SDK 条件。

<a id="dependencies"></a>
## 依赖

请准备匹配的 S100 DNN/UCP 开发环境、CMake >=3.16、C++17 编译器、OpenCV 开发库（`core`、`imgproc`、`imgcodecs`）及线程库。启动器使用 Python 3 和仓库共享清单支持，不自动安装依赖或下载模型；原生可执行文件推理时不依赖 Python。

CMake 查找 `hobot/dnn/hb_dnn.h`、`hobot/hb_ucp.h`、`dnn` 和 `hbucp`。非标准安装可在手动配置 CMake 时设置 `DNN_INCLUDE_DIR`、`UCP_INCLUDE_DIR`、`DNN_LIBRARY`、`UCP_LIBRARY` 和 `OpenCV_DIR`。头文件与库必须来自同一 SDK 环境。[测试目录](../../tests)提供带伪 SDK 头文件的故障注入夹具。

<a id="build"></a>
## 构建

以下命令均从仓库根目录执行。先查看解析结果，不构建、不加载 SDK：

```bash
python3 samples/vision/lanenet/runtime/cpp/launcher.py --target s100 --dry-run --build
```

按[模型说明](../../model/README_cn.md)显式准备模型。在依赖齐备的 S100 上，以下命令检查身份、模型和输出路径，再构建至 `runtime/cpp/build/s100` 并执行：

```bash
bash samples/vision/lanenet/runtime/cpp/run.sh --target s100 --build --output outputs/lanenet_cpp_first
```

如需指定 SDK 路径，可手动对本目录执行 CMake 配置并传入上述查找变量，然后构建 `lanenet` 目标。构建本身不执行推理。

<a id="run"></a>
## 运行

构建成功后，省略 `--build` 复用示例的二进制：

```bash
bash samples/vision/lanenet/runtime/cpp/run.sh --target s100 --output outputs/lanenet_cpp_next
```

显式指定二进制和模型时，将文件绑定到已发布契约。清单没有发布方校验和；启动器会把本地模型摘要记录到 `launch-report.json`，用于标识本次运行所用的字节。

```bash
python3 samples/vision/lanenet/runtime/cpp/launcher.py --target s100 --asset-id s:lanenet:s100/lanenet256x512.hbm --model-path /data/models/lanenet256x512.hbm --binary /data/bin/lanenet --test-img samples/vision/lanenet/test_data/lane.jpg --output outputs/lanenet_cpp_external
```

每次使用新输出目录。成功返回 0 的前提是生成原生 `report.json`；入口错误返回 2，原生非零返回码则保留。如果在创建结果目录前失败，仅向终端输出日志，不会保存启动报告；排障需要查看终端输出。

<a id="parameters"></a>
## 参数

以下为 Python 启动器（也是 `run.sh` 的入口）的默认值：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--target` | `s100` | `auto` 或 S100 契约；其余可选目标显式拒绝 |
| `--asset-id` | `null` | 自动选择已发布资产；指定外部模型时必填 |
| `--model-path` | `null` | 解析至示例的 `model/s100/lanenet256x512.hbm` |
| `--test-img` | `samples/vision/lanenet/test_data/lane.jpg` | OpenCV 读取的 BGR 图像 |
| `--output` | `outputs/lanenet_cpp` | 新结果目录 |
| `--instance-save-path` | `null` | 可选的额外嵌入特征显示图 |
| `--binary-save-path` | `null` | 可选的额外二值显示图 |
| `--binary` | `null` | 解析至 `runtime/cpp/build/s100/lanenet` |
| `--build` | `false` | 显式构建，与 `--binary` 互斥 |
| `--list-models` | `false` | 只列出清单身份，不执行 |
| `--dry-run` | `false` | 只打印解析后的命令，不执行 |

额外图片路径必须不存在、互不相同，且不能覆盖结果文件或启动日志。启动器先解析相对路径，再从仓库根目录执行原生二进制；Shell 包装入口会先切换到仓库根目录。

直接运行二进制时：

- **必填与默认参数**：`--model-path` 和 `--test-img` 必填；`--target`、`--output` 分别默认为 `s100`、`outputs/lanenet_cpp`，额外图片路径默认空。
- **参数语法**：兼容下划线别名（`--model_path`、`--test_img`、`--instance_save_path`、`--binary_save_path`）与 `--key=value`。
- **边界说明**：二进制本身不包含清单选择、自动构建、下载或摘要记录（需要运行溯源请使用启动器）；UCP 调度采用默认优先级与 `ANY` 核。

<a id="interface-lifecycle"></a>
## 接口与生命周期

`main.cpp` 解析选项后构造 `LaneNet model(model_path)`——构造函数在调用任何 SDK 之前校验板卡 S100 身份，随后加载 HBM、校验张量契约并分配可复用张量缓冲——再调用 `model.predict(image)` 并把结果交给产物写出模块。所有 DNN/UCP 类型都留在 `src/segment.cpp`（私有 `Impl`）中，`inc/segment.hpp` 只依赖 OpenCV 与标准库。

[LaneNet](inc/segment.hpp)单独暴露三个阶段，各阶段返回由调用者持有的数据：

| 阶段 | 输入 | 输出 / 契约 |
| --- | --- | --- |
| `preprocess` | 非空 `CV_8UC3` BGR 图像 | 独立连续 float32 NCHW `[1,3,256,512]`；BGR→RGB、INTER_AREA 缩放、/255、ImageNet 归一化 |
| `infer` | 预处理后的 float 向量 | 独立持有字节的原始张量，保留实际形状、类型、字节步长及分配大小 |
| `postprocess` | 原始张量向量 | `LaneResult`：独立持有的原始输出，加 float32 CHW `[3,256,512]` 嵌入特征和 uint8 `[256,512]` 标签（必须为 0 或 1） |
| `predict` | BGR 图像 | 组合上述三阶段，不写文件或绘图 |

原生输出必须有唯一的 float32 `[1,3,256,512]` 嵌入张量，以及唯一的 int64 `[1,1,256,512]` 或 `[1,256,512]` 二值张量。按唯一形状和类型绑定角色，不假设输出索引；有歧义则报错。其他数值输出按索引保留其类型、形状和步长；原生实现不查询输出名称。[Python 入口](../python/README_cn.md)按其 SDK 暴露的两个必需名称绑定。

张量复制检查所有字节步长，包括宽度填充，并拒绝重叠或越界布局。每条路径都检查 SDK 返回值——包括任务提交、等待与释放——已完成的任务恰好释放一次；作用域清理覆盖部分初始化、分配、提交和等待失败。错误以 C++ 异常抛出，入口打印后以退出码 2 退出。返回张量独立持有数据，推理任务释放后仍然有效。

<a id="results-interpretation"></a>
## 结果解释

| 文件 | 含义 |
| --- | --- |
| `raw_output_N.npy` | 全部实际输出，去除内存填充并保留精确类型及形状；int64 不经浮点转换 |
| `embedding.npy` | 原始 float32 `[3,256,512]` 嵌入特征，未裁剪、未聚类 |
| `binary.npy` | 已验证的 0/1 uint8 `[256,512]` 标签 |
| `instance_pred.png` | 裁剪后的嵌入通道显示，颜色仅表示特征幅值 |
| `binary_pred.png` | 二值标签乘 255 |
| `report.json` | 实际张量元数据、输出角色索引、模型名称及处理边界 |
| `launch-report.json` | 启动命令、UTC 时间段、返回码及模型/输入/二进制/报告的实际摘要 |
| `native.stdout.log`、`native.stderr.log` | 结果目录存在时保存的完整原生输出流 |

输出图像均保持 256×512 模型网格。不恢复原始分辨率，不执行聚类、跟踪、曲线拟合、精度测量或延迟测量。嵌入显示先裁剪至 [0,1]，乘 255，再按最近值、半数取偶舍入。数值对比使用原始嵌入特征，显示图用于可视化。完整原生 OpenCV/SDK 构建及板端推理需在目标环境执行。依赖缺失时检查 CMake 查找结果；身份拒绝时检查物理板卡；元数据拒绝时保留真实元数据，不通过改名或强制目标绕过检查。
