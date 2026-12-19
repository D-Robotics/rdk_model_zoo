[English](README.md) | 简体中文

# 模型评估 — CLIP 图文匹配

本文记录 CLIP 制品对的验证路径。没有发布 benchmark 表，因此不提供延迟或精度数值。

<a id="dataset"></a>
## 数据集

默认验证输入为 `samples/vision/clip/test_data/dog.jpg`，prompt 为 `a diagram` 和 `a dog`。BPE 词表随运行时提供：`samples/vision/clip/runtime/python/bpe_simple_vocab_16e6.txt.gz`。没有发布更大的评估数据集或准备脚本。

```text
# cwd：仓库根目录
samples/vision/clip/test_data/dog.jpg
samples/vision/clip/runtime/python/bpe_simple_vocab_16e6.txt.gz
# prompts：a diagram,a dog
```

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="environment"></a>
## 环境

使用 RDK X5 板端 `hbm_runtime` 执行图像编码器，以 CPU `onnxruntime` 执行文本编码器。Python 依赖为 NumPy、OpenCV、`ftfy==6.3.1` 和 `regex==2026.9.10`，词表随运行时提供。

<a id="command"></a>
## 评估命令

验证入口是 `runtime/python/main.py` 和 `run.sh`。下面的显式命令运行本示例并写入用户选择的图片：

```bash
# cwd：仓库根目录；前置：X5 两个模型制品已准备
python3 samples/vision/clip/runtime/python/main.py \
  --target x5 \
  --test-img samples/vision/clip/test_data/dog.jpg \
  --texts "a diagram,a dog" \
  --img-save-path /tmp/clip-eval/inference.png
# 预期：JSON scores/order 和 /tmp/clip-eval/inference.png；没有发布数值 benchmark
```

<a id="metrics"></a>
## 指标

| 指标 | 定义 | 条件 |
| --- | --- | --- |
| Cosine similarity | 每个文本特征与图像特征点积除以两者 L2 范数及 `1e-12` 稳定项。 | 一张图、N 个 prompt、float32 特征；分数保持 prompt 顺序。 |
| Rank order | 对 cosine 分数执行降序 `argsort`。 | 使用当前 NumPy 版本的 argsort 平局排序规则。 |

本示例没有发布延迟、top-k、检索或分类指标。

<a id="outputs"></a>
## 输出

运行时将标注图片按 `--img-save-path` 精确写出，并打印 JSON `scores`/`order`。

<a id="reference-results"></a>
## 参考结果

没有公开数值 benchmark 表。验证预期是定性的：对于 `dog.jpg`，`a dog` 的分数应高于 `a diagram`。

| 参考项 | 值 | 条件 | 来源 |
| --- | --- | --- | --- |
| Dog prompt 排序 | `a dog` 排在 `a diagram` 之前 | X5 制品对、随附 BPE、`dog.jpg`、cosine 排序 | X5 平台源 evaluator README |

<a id="boundaries"></a>
## 适用范围

- 没有独立数据集评估器或公开 benchmark。
- 文本编码器是 CPU ONNX，板端需要 ONNX Runtime。
- 本示例只覆盖图文相似度，不包含 C++、训练或文本生成任务。

## 许可

评估文档遵循仓库 [LICENSE](../../../../LICENSE) 的 Apache-2.0。

### COCO 图文检索

使用 [COCO 2017 验证图像和图像描述](https://cocodataset.org/#download)，在仓库根目录执行以下命令。模型需先通过 DataComp 导出校验。

```bash
python -m samples.vision.clip.evaluator.retrieval --annotation captions_val2017.json \
  --images val2017 --image-model datacomp-s/image.onnx --text-model datacomp-s/text.onnx \
  --output retrieval-float
```

5,000 张图像和 25,014 条描述分别按 ID 排序，同分时保持候选库原始顺序。计算双向 Recall@1、5、10。以图搜文命中该图任意描述即可，以文搜图需命中所属图片。分词长度限制为 77，截断时保留结束词元。板端选择对应后端和编译后的图像模型。仅在检索评测时，可用 `--cache retrieval-float` 复用同一描述文件和文本模型生成的 CPU 特征。

### MobileCLIP2-B 文本编码器一致性

Ultralytics 的指定版本 `mobileclip2_b.ts` 提供文本入口。在已安装 PyTorch 和 CLIP 分词依赖的主机上生成参考向量，再使用导出的 opset 17 文本模型核对。请在仓库根目录执行，每次使用新的输出目录。

```bash
python -m samples.vision.clip.evaluator.text_parity reference \
  --source mobileclip2_b.ts --annotation captions_val2017.json --output text-ref
python -m samples.vision.clip.evaluator.text_parity check \
  --model mobileclip2-b/text.onnx --reference text-ref --output text-ort
```

板端 CPU 验证时，复制参考目录和 ONNX 文件到板卡，使用 ONNX Runtime 执行第二条命令。两端按描述 ID 升序处理全部 25,014 条文本，每条输入包含 77 个词元。程序核对参考文件摘要，并检查输出为有限的 512 维单位向量。实际向量和指标写入输出目录。绝对和相对容差各为 1e-4，任一分量超过两项合计的容差时程序报错。该项仅验证文本向量，图文检索召回率与 BPU 性能另测。

板卡内存有限时，在安装了 ONNX 的主机执行下方第一条命令。程序将大型常量单独保存，并验证重新合并后的模型与原始 ONNX 逐字节一致。把完整的拆分目录、原始模型和参考目录复制到板端，在仓库根目录执行第二条命令。此 CPU 模式关闭 ONNX Runtime 图优化和权重预打包，校验三个模型文件的摘要，输入和容差保持不变。

```bash
python -m samples.vision.clip.evaluator.text_parity pack --model mobileclip2-b/text.onnx --output text-packed
python -m samples.vision.clip.evaluator.text_parity check --model mobileclip2-b/text.onnx --reference text-ref --external text-packed --output text-ort-packed
```
