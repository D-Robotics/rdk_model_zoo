[English](README.md) | 简体中文

# LiteAvatar 音频驱动数字人

在 RDK S100、S100P 与 S600 上离线渲染音频驱动数字人：输入语音音频，
输出合成好的数字人视频。

来源：[HumanAIGC/lite-avatar](https://github.com/HumanAIGC/lite-avatar)（MIT）

<a id="overview"></a>

## 概述

Python 运行时的 `LiteAvatarPipeline.predict` 一次处理整段语音。
四个 HBM 模型各自执行 `preprocess → infer → postprocess`。

- 音频前端通过 Kaldi fbank、7/6 低帧率堆叠和 CMVN 提取 Paraformer 特征。
  音频编码器输出 50 路隐层状态。
- audio2mouth 以 30 帧为窗口预测嘴部参数。运行时对重叠片段做交叉淡化，
  再用 Butterworth 滤波器平滑参数。
- 人脸编码器为参考帧生成特征金字塔。解码器根据这些特征和嘴部参数逐帧
  生成嘴部图像，渲染器用羽化掩膜将其合成到循环播放的背景上。
- 板端 VPU 将画面编码为 H.264。FFmpeg 将视频和 AAC 音频封装为 MP4，
  `ffprobe` 检查文件是否包含音视频两条轨道。

CLI 和 Python API 见[运行时文档](runtime/python/README_cn.md)。

### 算法背景

- LiteAvatar（HumanAIGC）利用 Paraformer 隐层状态中的发音信息，
  由 audio2mouth 为每帧生成 32 个嘴部参数。解码器通过 InstanceNorm
  模块和 2 倍上采样生成符合当前姿态的嘴部图像。
- 四个模型的量化配置都将全部节点设为 INT16，编译器会为少数算子选择
  其他精度。解码器通过 `run_on_cpu` 列表让 21 个归一化节点保留 FP32，
  详见[转换文档](conversion/README_cn.md)。

<a id="directory"></a>
## 目录结构

```text
lite_avatar/
├── conversion/  # 导出、变换、量化校准与编译配置
├── evaluator/   # 帧级输出质量对比
├── model/       # 已发布产物的身份、准备与校验
├── runtime/     # Python 推理（main.py、cli.py、spec.py、avatar.py、frontend.py、media_worker.py）
├── test_data/   # 捆绑的示例音频；数字人数据准备
├── tests/       # 宿主机测试（SDK 替身，无需上板）
├── README.md    # 英文说明
├── README_cn.md # 中文说明
└── requirements-host.txt  # 宿主机 Python 依赖
```

<a id="support-matrix"></a>
## 支持矩阵

Python 运行时支持 S100、S100P 和 S600，不支持 X5。各平台均使用 VPU
进行 H.264 背景解码和视频编码。详见[各平台配置](evaluator/README_cn.md#runtime-configurations)。

请从本地模型包获取或自行编译与目标平台匹配的 `encoder`、`audio2mouth`、
`net_encode` 和 `net_decode`，按[模型准备](model/README_cn.md)中的说明放入
`model/<target>/`。

<a id="prerequisites"></a>
## 环境要求

- 按[模型准备](model/README_cn.md)完成校验的四个 HBM 产物，位于
  `model/<目标>/`（本地包或自行编译；`verify.py --target <t>`）。
- 按上游固定版本 `sample_data.zip` 解压出的数字人数据目录（见
  [测试数据](test_data/README_cn.md)；默认位置 `test_data/preload`），外加
  **一次性主机背景预处理**：自带的 `bg_video.mp4` 为 MPEG-4 Part 2，需在
  主机上转码一次生成 `bg_video.h264` 与 `bg_video.json` sidecar（见
  [运行时背景预处理](runtime/python/README_cn.md#background-prep)）。
- [运行时文档](runtime/python/README_cn.md)中的板端依赖（`hbm_runtime`、
  `hobot_vio`、Torch 2.3.1/torchaudio、NumPy、SciPy、Pillow、soundfile）、
  系统 `liblz4`，以及 PATH 上的 `ffmpeg`（含 `ffprobe`）——写视频需要；
  仅 `--no-encode` 不需要。

<a id="quickstart"></a>
## 快速开始

命令均从仓库根目录执行。第 1–2 步在任意有 FFmpeg 的主机上准备数据；
第 3–4 步在拷贝好数据的板卡上运行。

在主机上：

```bash
# 1. 下载并校验数字人数据（一次性，约 5 MB）
#    成功：shasum 输出 "sample_data.zip: OK"
cd <任意目录>
wget https://github.com/HumanAIGC/lite-avatar/raw/5b7ec850945e03d56fb290b05fb68440c359fa86/data/sample_data.zip
echo "d1c77b2df48b7fd7f19e6eef52bc5107e3131dd9777162faf2576f9451f69d7b  sample_data.zip" | shasum -a 256 -c -
unzip sample_data.zip -d <repo>/samples/vision/lite_avatar/test_data/
cd <repo>

# 2. 一次性准备背景（脚本只读原始 .mp4）
#    成功：bg_video.h264 + bg_video.json 位于 test_data/preload/
python3 samples/vision/lite_avatar/test_data/prepare_background.py \
    --data samples/vision/lite_avatar/test_data/preload
```

把预处理好的数字人数据（含 `bg_video.h264` 与 `bg_video.json`）和模型
产物拷到板上，然后在板上：

```bash
# 3. 校验产物集（S100P/S600 加 --target s100p / s600）
#    成功：verify.py 退出码 0 并逐项打印摘要匹配
python3 samples/vision/lite_avatar/model/verify.py --target s100

# 4. 渲染捆绑的示例语音
#    输出：outputs/lite_avatar/avatar.mp4（166 帧 @ 30 fps，已混音）
#    成功：退出码 0 且出现 "Video written" 汇总行
bash samples/vision/lite_avatar/runtime/python/run.sh --target s100 \
    --audio samples/vision/lite_avatar/test_data/asr_example.wav
```

`--target` 选择产物集且须与板卡一致（其他板卡用 `s100p` / `s600`）；
默认 `--encoder auto` 在所有受支持目标上解析为 VPU H.264 编码器，
`--no-encode` 只渲染不写盘。

<a id="expected-results"></a>
## 预期结果

运行会打印音频/渲染各阶段耗时、渲染速率（`Rendered 166 frames ... in
...s (... fps)`）与 `Video written: outputs/lite_avatar/avatar.mp4
(encoder: hardware)`，随后退出码 0。输出为可解码的 H.264 MP4：背景循环
帧与动画嘴部 ROI 的数字人几何，30 fps，输入音频已混流。产物缺失时以退出码
2 失败并给出准备指引；自行编译的产物集按[模型准备](model/README_cn.md)
通过 `--models-manifest` 运行。

输出质量用 [evaluator/evaluate_frames.py](evaluator/evaluate_frames.py)
与参考渲染对比衡量；自行编译产物集的产物级校验见
[转换文档](conversion/README_cn.md#validation)。

各平台在 166 帧示例上的渲染速率、端到端耗时和计时范围见
[性能测试结果](evaluator/README_cn.md#performance)。

<a id="entry-points"></a>
## 入口

- 模型准备：[model/README_cn.md](model/README_cn.md)
- Python 运行：[runtime/python/README_cn.md](runtime/python/README_cn.md)
- 转换：[conversion/README_cn.md](conversion/README_cn.md)
- 评估：[evaluator/README_cn.md](evaluator/README_cn.md)
- 测试数据：[test_data/README_cn.md](test_data/README_cn.md)

<a id="license"></a>
## 许可

- 样例代码按仓库顶层 LICENSE 中的 Apache-2.0 许可分发。
- 上游 [lite-avatar](https://github.com/HumanAIGC/lite-avatar) 固定在
  `5b7ec850945e03d56fb290b05fb68440c359fa86`，MIT 许可全文见
  [LICENSE-LiteAvatar](LICENSE-LiteAvatar)。
- 转换脚本使用随上游代码提供的 FunASR 前端处理 CMVN（`am.mvn`），
  MIT 许可见 [conversion/LICENSE-FunASR](conversion/LICENSE-FunASR)。
- 示例音频 `test_data/asr_example.wav` 随 ModelScope Paraformer 包按
  Apache-2.0 许可分发，见 [test_data/README.md](test_data/README.md)。
- ModelScope 上的 [HumanAIGC-Engineering/LiteAvatarGallery](https://modelscope.cn/models/HumanAIGC-Engineering/LiteAvatarGallery)
  模型卡未声明权重许可。请按[转换文档](conversion/README_cn.md)自行下载并准备权重。
