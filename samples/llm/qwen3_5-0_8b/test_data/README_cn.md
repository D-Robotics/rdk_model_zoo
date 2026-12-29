[English](README.md) | 简体中文

# 测试图片

供 `runtime/cpp/run.sh see` 和聊天窗口使用的图片。任意 JPEG 或 PNG 都可以，每张图会自动使用长宽比最接近的 BPU 编码器。

## 目录结构

```text
test_data/
├── eagle.jpg    # 1280×853 白头海雕照片（横图，使用 576×352 编码器）
├── letter.jpg   # 900×1400 预约通知（竖图，使用 352×576 编码器）
├── README.md
└── README_cn.md
```

## 使用

```bash
# cwd：samples/llm/qwen3_5-0_8b
./runtime/cpp/run.sh see test_data/eagle.jpg "What is in this picture?"
./runtime/cpp/run.sh see test_data/letter.jpg "When is my appointment, and what should I bring?"
```

对于预约通知，模型应答出 3 月 9 日星期二、下午 2:30、214 房间，以及要带身份证件、保险卡、药物清单和就诊前 6 小时不能进食。它是个小模型：可能补充图里没有的细节，简单的时间计算也会出错（问几点开始不能吃东西，它曾答成下午 1:30，正确是早上 8:30）。

## 来源

- `eagle.jpg`：Lisa Hupp，美国鱼类及野生动物管理局，公有领域。
- `letter.jpg`：为本示例制作，诊所和人名均为虚构。
