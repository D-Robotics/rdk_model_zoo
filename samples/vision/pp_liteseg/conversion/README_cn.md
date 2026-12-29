[English](README.md) | 简体中文

# PP-LiteSeg 转换配方

<a id="source-model"></a>
## 源模型

使用 PaddleSeg PP-LiteSeg-STDC1，配置 `configs/pp_liteseg/pp_liteseg_stdc1_cityscapes_1024x512_scale0.5_160k.yml`，输入为静态 NCHW RGB `(1,3,512,1024)`。从 [PaddleSeg](https://github.com/PaddlePaddle/PaddleSeg) 或自己的训练取得权重，导出前记录所选 PaddleSeg 版本和权重文件。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── onnx_export/  # onnx_export 相关文件
├── ptq_yamls/  # ptq_yamls 相关文件
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── build_bin.sh  # Shell 脚本
└── prepare_calibration.py  # Python 脚本
```

<a id="toolchain-targets"></a>
## 工具链与目标

使用 X5 `bayes-e` 工具链：PaddlePaddle 3.0.0、Python 3.8–3.10 和 OE 1.2.8。按下方命令安装与所选 PaddleSeg 版本匹配的 paddle2onnx、onnx 和 onnxsim。

```bash
# Export environment, separate from the board SDK environment
python3 -m pip install paddlepaddle==3.0.0 paddle2onnx onnx onnxsim
# Obtain and select the PaddleSeg revision required by your checkpoint first.
git clone https://gitee.com/paddlepaddle/PaddleSeg.git /data/PaddleSeg
python3 -m pip install -r /data/PaddleSeg/requirements.txt
python3 -m pip install -e /data/PaddleSeg
# cwd: repository root; source OE image location (availability not rechecked)
wget https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz
docker load -i docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz
docker run -it --rm -v "$(pwd):/open_explorer" -w /open_explorer openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 /bin/bash
# Inside OE container:
hb_mapper --version
hb_perf --version
```

可选源安装包：[OE SDK](https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/horizon_x5_open_explorer_v1.2.8-py310_20240926.tar.gz)、[中文手册](https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/x5_doc-v1.2.8-py310-cn.zip)、[英文手册](https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/x5_doc-v1.2.8-py310-en.zip)。使用匹配的 OE 1.2.8 安装包与手册。

按需下载 OE 1.2.8 SDK 与中英文手册：

```bash
wget https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/horizon_x5_open_explorer_v1.2.8-py310_20240926.tar.gz
wget https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/x5_doc-v1.2.8-py310-cn.zip
wget https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/x5_doc-v1.2.8-py310-en.zip
```

<a id="export"></a>
## 导出

```bash
# cwd: repository root; export environment, trained weights supplied by user
cd samples/vision/pp_liteseg/conversion
PADDLESEG_DIR=/data/PaddleSeg CHECKPOINT=/data/checkpoints/pp_liteseg_stdc1_cityscapes.pdparams EXPORT_DIR="$PWD/inference_model/pp_liteseg_stdc1_cityscapes_1024x512" ONNX_DIR="$PWD/onnx" bash onnx_export/export_pp_liteseg_stdc1_onnx.sh
```

- **路径解析**：进入 PaddleSeg 前解析权重路径；`CONFIG` 如非绝对路径则相对该外部目录，上例中 `EXPORT_DIR`/`ONNX_DIR` 采用绝对路径以避免工作目录歧义。
- **导出流程**：按 Paddle 3 配方由 `tools/export.py` 生成 `model.json`/`model.pdiparams`，再以 opset 11 执行 `paddle2onnx` 并通过 `onnxsim` 固定尺寸；缺少权重或配置会在导出前失败。
- **预期产物**：`onnx/pp_liteseg_stdc1_cityscapes_1024x512_sim.onnx`。

编译前核对输出名称、形状和数据类型。统一运行时要求 `(1,512,1024,1)` int32 类别图；外部导出配方需先验证能产出这一部署边界。logits 输出需要明确验证的图适配或另行支持的运行时契约，改文件名或再做一次 argmax 不能解决契约不符。

<a id="calibration"></a>
## 校准

使用代表性道路场景；源配方建议 20–50 张。脚本将解码的 BGR 转为 RGB，以 INTER_LINEAR 缩放到 1024×512，写出 little-endian float32 NCHW `(1,3,512,1024)` 原始 0..255 值。不要重复归一化：YAML 使用均值 123.675/116.28/103.53，缩放系数 1/58.395、1/57.12、1/57.375。

```bash
# cwd: repository root; Python + OpenCV + NumPy, no OE/board required
cd samples/vision/pp_liteseg/conversion
python3 prepare_calibration.py --src /data/cityscapes/calibration_images --out calibration_data_rgb_f32_1024x512 --width 1024 --height 512 --num 50 --seed 0
```

每个张量 6,291,456 字节。--num 默认 50，--seed 默认 0；递归收集 jpg/jpeg/png/bmp，排序后按需确定性无放回抽样。唯一文件名保留不同目录下同名图片。输出目录或同级清单已存在时拒绝执行，新一轮须选择新目录。选中图片无法解码时返回错误。同级 `calibration_data_rgb_f32_1024x512.manifest.json` 记录形状、seed 和输入输出摘要，编译目录仅包含原始张量。校准图片应能代表实际应用的输入分布。

<a id="compile"></a>
## 编译

```bash
# cwd: repository root, inside OE container; ONNX and calibration already prepared
cd samples/vision/pp_liteseg/conversion
hb_mapper checker --model-type onnx --march bayes-e --model onnx/pp_liteseg_stdc1_cityscapes_1024x512_sim.onnx
hb_mapper makertbin --config ptq_yamls/pp_liteseg_stdc1_cityscapes_1024x512_nv12.yaml --model-type onnx
# Alternative orchestration of checker + makertbin + hb_perf:
bash build_bin.sh
```

- 正常构建选择直接命令或 `build_bin.sh` 其一，并查看 `checker` 日志中的不支持算子。
- YAML 保留源相对 ONNX/校准路径与 `working_dir`，`build_bin.sh` 预期产物位于 `ptq_yamls/..._output` 且在缺少 `.bin` 时返回非零错误。
- 使用 `CAL_SRC` 时会先在新目录准备校准数据；覆盖 `MODEL` 或 `CONFIG` 时须保持 YAML 内路径一致（`MODEL` 仅影响 `checker` 输入）。

<a id="validation"></a>
## 验证

须检查实际元数据，并在相同输入下逐像素比较类别 ID。源文档的 logits 余弦阈值 ≥0.95 仅在两侧显式暴露相同 argmax 前 logits 时适用，不能用于整数类别 ID。数据集 mIoU 需要标注验证集和数据集执行器，本示例未提供该执行器。

```bash
# cwd: sample directory inside OE; source expected compiler output location
hb_perf conversion/ptq_yamls/pp_liteseg_stdc1_cityscapes_1024x512_nv12_output/pp_liteseg_stdc1_cityscapes_1024x512_nv12.bin
# cwd: sample directory on X5, published model explicitly prepared
hrt_model_exec model_info --model_file model/pp_liteseg_stdc1_cityscapes_1024x512_nv12.bin
hrt_model_exec perf --model_file model/pp_liteseg_stdc1_cityscapes_1024x512_nv12.bin --core_id=0 --thread_num=1 --profile_path="."
```

<a id="artifacts"></a>
## 产物

预期产物链：训练.pdparams → 推理 model.json/model.pdiparams → 原始／简化 ONNX → OE 日志和 *_output BIN → 本地验证报告。为本地编译模型保留权重文件、PaddleSeg 版本、环境版本、校准清单、模型摘要和日志。不要因文件名相同就覆盖发布模型。自定义文件可显式指定运行时 asset-id 请求相同张量契约；其文件身份由观察摘要与编译记录标识。

<a id="known-gaps"></a>
## 补充准备

缺少钉住的 checkpoint/PaddleSeg/导出包组合；未随附导出图或编译产物；输出元数据、数值精度和性能未在本仓库验证。源文档预期的约 95 FPS／10.5 ms 不是本仓库的实测值。不支持算子需要检查，不能盲目删除 argmax，因为运行时边界已经是类别图。把 calibration_type 改为 mix 或补充代表性数据属于需要重新验证的实验，不是保证有效的修复。

## 复现 S 系列浮点 logits 导出

使用 `requirements-export.txt` 建立独立导出环境，并检出 PaddleSeg 提交 `3c4db66de1d9d59d0628ed87590b6308a2f4aa2a`。官方权重 URL 记录于 `source_export_20261104.json`（观测 SHA-256：`86543ad69437495f8e7688d497a52d2472ee098efa918dcfa551803570f5edf3`）。

```bash
python onnx_export/export_logits.py --source /path/to/PaddleSeg --checkpoint /path/to/model.pdparams --output /path/to/new-export --samples /path/to/a.jpg /path/to/b.jpg /path/to/c.jpg
python prepare_calibration.py --src /path/to/representative-road-images --out /path/to/calibration/normalized --num 33 --seed 42 --source-logits
```

- **严格权重导出**：脚本严格加载全部训练张量，并将上游固定版本引入的 3 个非训练注意力缩放系数重构为 `Constant(1)`，保持原始 `(1 - attention)` 计算。
- **校准输入域**：务必传入 `--source-logits`，使校准数据与 S 系列运行时一致（RGB `[-1, 1]`），不要混用旧版 0..255 原始值或 ImageNet 归一化张量。
- **主机一致性校验**：记录中的导出在独立目标 PTQ 前使用 33 张道路场景图片通过了全量 logits 浮点/CPU SDK 一致性校验（`atol=1e-4`，`rtol=1e-3`）。

<!-- BEGIN CPU S CONVERSIONS 20261104 -->

## S 系列 CPU PTQ 转换规格（2026-11-04）

每个 S 系列目标板卡均使用独立 INT16 PTQ 配置，对应的编译器元数据、OE 报告与摘要记录于 `converted_targets_20261103.json`；板端精度与吞吐基准尚待实测。

| Target | Native variant | Manifest filename | SHA-256 | Bytes |
|---|---|---|---|---:|
| s100 | `stdc1-cityscapes-1024x512-logits-int16-cpuptq-o1-20261104` | `s100/pp_liteseg_stdc1_cityscapes_nashe_1024x512_featuremap_int16_cpuptq_20261104_20261103_o1.hbm` | `6cee553d56e66ab2008aac8a7cf982f48a5ef75f4ddcada1b9dae547a1212491` | 227956272 |
| s100p | `stdc1-cityscapes-1024x512-logits-int16-cpuptq-o1-20261104` | `s100p/pp_liteseg_stdc1_cityscapes_nashm_1024x512_featuremap_int16_cpuptq_20261104_20261103_o1.hbm` | `b704d7922bfbd9a5903ae00376875b123fb27118c238dc5964b565387290dff1` | 227767152 |
| s600 | `stdc1-cityscapes-1024x512-logits-int16-cpuptq-o1-20261104` | `s600/pp_liteseg_stdc1_cityscapes_nashp_1024x512_featuremap_int16_cpuptq_20261104_20261103_o1.hbm` | `f443ec10a16a71bbae53062d0a992e4fcd656dae7fe01764d4c1d5b96909f611` | 13808424 |

<!-- END CPU S CONVERSIONS 20261104 -->
