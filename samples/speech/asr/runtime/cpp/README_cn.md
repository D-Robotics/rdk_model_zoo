[English](README.md) | 简体中文

# ASR 原生运行时

<a id="overview"></a>
## C++ 推理

使用 Wav2Vec2 在 S100/S600 上转录固定长度音频片段。程序准备波形张量，并通过 CTC 或逐帧模式解码模型输出。

<a id="directory"></a>
## 目录结构

```text
cpp/
├── inc/  # asr.hpp（解码与模型契约）、cli.hpp（CLI）、frontend.hpp
├── src/  # asr.cpp（预检 + 模型 + UCP 绑定）、cli.cpp、frontend.cpp、main.cpp
├── tests/  # 自动化测试
├── CMakeLists.txt  # 源码或数据文件
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── launcher.py  # Python 脚本
└── run.sh  # 运行示例
```

<a id="supported-boards"></a>
## 支持范围
原生流程支持 S100/S600、固定词表 ASR 与完整文件分块处理。X5/S100P 无对应发布制品，运行时会拒绝这些目标。SDK 适配和启动器使用匹配的板端 SDK 与模型制品。

<a id="dependencies"></a>
## 依赖
C++17、CMake >=3.18、libsndfile/libsamplerate 开发头文件与库；CLI 使用 `nlohmann/json.hpp`。WAV PCM/float 支持取决于安装的 libsndfile 构建；其他格式取决于启用的编解码器。不需要 OpenCV 或 gflags。

真实推理还需匹配 UCP SDK 的 `dnn/hb_dnn.h`、`hb_ucp.h`、`hb_ucp_sys.h`、`libdnn`、`libhbucp`。启动器需 Python 3.10+ 和 PyYAML 以使用共享选择工具，不依赖 Python 音频/SciPy 或 `hbm_runtime`。依赖与模型须显式准备；启动器不安装或下载它们。

<a id="build"></a>
## 构建
在匹配板卡上，`run.sh --build` 先核对板卡、模型和输入，再将识别出的 `s100` 或 `s600` 传入 CMake。直接运行 CMake 时必须指定 `-DRDK_TARGET=s100` 或 `-DRDK_TARGET=s600`，不接受 `auto`。

启动器按目标在 `build/<target>` 中配置 Release 构建，开启 `ASR_BUILD_SDK` 和 `ASR_BUILD_CLI`，关闭测试。它保存构建日志并运行 `asr_demo`。用 `--binary` 可指定已有可执行程序，加载时仍核对目标和张量元数据。

- 库构建默认关闭 SDK 和 CLI，`asr_frontend` 和 `asr_model` 无需厂商头文件。开启 SDK 后才编译 `src/asr.cpp` 中的 UCP 绑定。构建 `asr_demo` 需同时开启 SDK 和 CLI，单独开启 CLI 会失败。
- 交叉编译需目标编译器和 sysroot。X5 与 UCP 头文件同时可见时构建会失败。
- 自定义安装可指定 CMake 安装前缀，或设置 `ASR_DNN_INCLUDE`、`ASR_UCP_INCLUDE`、`ASR_UCP_SYS_INCLUDE`、`ASR_DNN_LIBRARY`、`ASR_UCP_LIBRARY`、`ASR_JSON_INCLUDE`。

<a id="run"></a>
## 运行
从仓库根目录执行以下检查，不需要板卡或模型：
```bash
python3 samples/speech/asr/runtime/cpp/launcher.py --list-models
python3 samples/speech/asr/runtime/cpp/launcher.py --target s100 --dry-run
python3 samples/speech/asr/runtime/cpp/launcher.py --target s600 --dry-run
```
在 S100 显式安装依赖后执行：
```sh
# cwd: repository root, on the matching S100 board with its SDK installed
bash samples/speech/asr/model/download.sh --target s100
bash samples/speech/asr/runtime/cpp/run.sh --target s100 --build
# Later run: reuse the built binary and choose a new output directory
bash samples/speech/asr/runtime/cpp/run.sh --target s100 --decode-mode ctc --output-dir outputs/asr_cpp_ctc
```
S600 应下载 s600 制品并替换 target，不复用 S100 文件。默认 auto 读取本机身份，每次启动使用新输出目录。`run.sh` 根据自身位置定位并支持 `PYTHON` 环境变量；默认音频/词表相对 sample 定位，用户的相对路径和输出路径相对当前目录。下表原生二进制默认值以仓库根目录为运行目录。

<a id="parameters"></a>
## 参数
| Launcher option | Default | Meaning / 含义 |
| --- | --- | --- |
| `--target` | `auto` | Local identity; explicit s100/s600 for host dry-run / 本机识别，主机预检须指定 |
| `--asset-id` | `None` | Exact publication identity / 精确发布身份 |
| `--model-path` | `None` | External path requires exact asset-id / 外部路径须同时指定身份 |
| `--audio-file` | `samples/speech/asr/test_data/chi_sound.wav` | Sample-relative default / 默认相对 sample 定位 |
| `--vocab-file` | `samples/speech/asr/test_data/vocab.json` | Fixed vocabulary / 固定词表 |
| `--decode-mode` | `legacy` | ctc 或逐帧解码；默认 `legacy` 保留重复 ID 与 `|` / decode mode |
| `--output-dir` | `outputs/asr_cpp` | New launch directory / 新启动记录目录 |
| `--build` | `false` | Explicit native build; conflicts with binary / 显式构建，与 binary 互斥 |
| `--binary` | `None` | Otherwise runtime/cpp/build/TARGET/asr_demo / 默认使用目标构建目录 |
| `--list-models` | `false` | List without SDK / 无 SDK 列表 |
| `--dry-run` | `false` | Prepare without building/inference / 只准备，不构建或推理 |
列表与 dry-run 互斥。不提供优先级/核心、采样率或窗口长度覆盖：UCP 使用 `HB_UCP_BPU_CORE_ANY`，已发布模型固定为 16000 Hz 下 30000 点。外部模型路径必须同时指定精确 asset-id。启动器按清单验证后记录实际摘要；发布方未提供 SHA 时，来源仍未独立认证。

原生 `asr_demo` 是另一层接口，参数如下。Required 表示必填、无默认值，重复/未知/缺值参数均拒绝。正常用户使用启动器，它会传入完整身份和绝对路径。
| Binary option | Default |
| --- | --- |
| `--target` | Required: s100 or s600 |
| `--asset-id` | Required: s:asr:TARGET/asr.hbm |
| `--model-path` | Required |
| `--model-sha256` | Required: 64 hexadecimal digits |
| `--audio-file` | samples/speech/asr/test_data/chi_sound.wav |
| `--vocab-file` | samples/speech/asr/test_data/vocab.json |
| `--output-dir` | outputs/asr_cpp/result |
| `--decode-mode` | legacy |
| `--help` | false |

<a id="interface-lifecycle"></a>
## 接口与资源生命周期
`AudioReader` 独占 libsndfile 句柄；`next(AudioChunk&)` 返回自有交错浮点数据及源采样率/声道、帧偏移/块索引。正常 EOF 清空输出并返回 false，读取失败抛异常。每块读取 `ceil(30000 × 原采样率 / 16000)` 帧，不执行归一化或推理。

`ASR` 在 `inc/asr.hpp` 声明，在 `src/asr.cpp` 实现。`main` 构造模型并对每个音频块调用 `predict`。头文件还定义了 `DecodeMode`、`validate_vocabulary`、`decode_ids`、`decode_logits`、`source_chunk_size` 和 `normalize_and_pad`。

- 注入构造函数接收 Runner、实测输出步数（正数）、有序的 3503 项词表及解码模式，默认使用 Legacy。
- 原生构造函数接收 `SdkModel`、必需的预检函数和词表。模型持有 UCP runner，通过 `metadata()` 提供实测元数据。未启用 SDK 的库不允许原生构造。

**逐块处理**

- `preprocess(AudioChunk)` 验证有限值、均值混声、逐窗口使用 `SRC_SINC_BEST_QUALITY` 重采样，以方差加 1e-5 归一化后补零到 30000，返回自有浮点数据和有效长度。空/错误几何/超长/不足一个目标点的输入拒绝。
- `infer(PreparedChunk)` 验证定长有限输入，仅调用 runner 一次，返回自有原始 logits。
- `postprocess(raw)` 核对 `[1,T,3503]`、有限值并解码。Legacy（默认）逐帧 argmax 后按原文拼接 token，保留重复 ID 和 `|`，仅删除 `<pad>`。CTC 折叠连续 ID、去 blank 0、将词分隔符 `|` 转为空格并去掉首尾空白。
- `predict(AudioChunk)` 只组合一次三阶段，返回自有 `Prediction`（解码文本及报告所需的有效目标采样数）。读音频、词表解析和报告保存留在任务类外部：`src/cli.cpp` 的 `RunWorkspace` 负责报告生命周期（输出目录独占、元数据/分块记录、完成时重校验摘要、`result.json`/`failed.json`）。

`SdkRunner` 必须在 SDK 调用前执行 `make_preflight(model_digest, vocabulary_path)`：核对本机精确目标（包含 S100P 别名）、模型字节及固定词表 SHA。`load_vocabulary` 将同一份哈希校验后的字节解析为 3503 个有序 token。

原生适配器接受一个有名称的模型、无量化 FLOAT32 `[1,30000]` 输入和 `[1,T,3503]` 输出，并在分配前验证正容量、无重叠的 float 对齐字节步长及 T；整数 SCALE 输出由 [Python 运行时](../python/README_cn.md)支持。

输入补齐区域清零，浮点值按实际步长复制；检查输入缓存清理、同步 UCP 推理与输出缓存失效，并返回拥有独立内存的紧凑 logits。

模型/张量所有者清理部分初始化，包括返回错误但取得非空地址的分配；返回成功但地址为空则拒绝。清理走不抛异常的析构路径：对已获得的 tensor 与模型句柄调用 `hbDNNRelease`/free 释放，不检查返回码、不报告错误。不要并发复用 SDK 实例，捕获它的 Runner 不能比实例存活更久。

<a id="results-interpretation"></a>
## 结果解释
启动器退出 0 要求子进程返回 0，且 `native-sdk` 报告包含身份、张量元数据、分块几何和拼接文本。

新目录包括 `launch-report.json`、实际运行的 configure/build/native 命令的 stdout/stderr 日志，以及 `result/` 原生结果。启动记录包含精确 argv/cwd、UTC 起止时间/返回码、程序/模型/音频/词表/报告摘要与发布方校验状态。预检模式记录 `executed: false`。

`result/result.json` 使用 `rdk-model-zoo/asr-native-run/v1`，包含后端、目标/制品、摘要、解码/前端/配置、实测模型/张量元数据及 `chunks`。每块记录索引、原始帧偏移/数量/采样率、有效目标点数和文本；`text` 不插入额外分隔符地拼接完整文件。

原生输出目录创建后的失败写入 `failed.json`，包含已完成块和错误；启动器保留日志并标记失败。报告自身无法写入时，stderr 保留错误。结束时再次核对输入哈希以检测执行期间变化。结果不包含置信度或时间戳字段。

窗口独立，不跨块保留语言模型、重叠或解码/重采样状态。末块补零后仍解码全部帧，因为模型元数据不提供有效帧数。

Python Fourier 与 C++ sinc 前端使用不同算法，短窗口的差异更明显。[上游 simple API](https://libsndfile.github.io/libsamplerate/api_simple.html)介绍原生重采样器。参考性能数据及测量条件见[评估文档](../../evaluator/README_cn.md)。

## 排错
身份不符：使用精确支持板型。缺模型：按[模型文档](../../model/README_cn.md)准备。SDK 配置失败：补齐匹配头文件/库与编译器。词表摘要不符：使用随附词表。张量契约错误：按 FLOAT32 输入与步长要求检查制品和 SDK 元数据。目录已存在：改用新目录。
