[English](README.md) | 简体中文

# 测试数据来源

X5 默认使用 `x5/paddleocr_test.jpg`，S 系列默认使用 `s100/gt_2322.jpg`。运行方式见[快速体验](../README_cn.md#quickstart)。

## 目录结构

```text
test_data/
├── s100/  # s100 相关文件
├── x5/  # x5 相关文件
├── FangSong.ttf  # C++ 文本渲染字体
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```


| 文件 | 原始来源 | SHA-256 | 许可说明 |
| --- | --- | --- | --- |
| `x5/paddleocr_test.jpg` | `platforms/x5/samples/vision/paddleocr/test_data/paddleocr_test.jpg` | `5b4a7fb523c7c459c8d3cec67480c1872cd7b3674b34505467420561ad8c577e` | 见 X5 Apache-2.0 license |
| `s100/gt_2322.jpg` | `platforms/s/samples/vision/paddle_ocr/test_data/gt_2322.jpg` | `18a214e1c637fb3a53f71673c6f6a689b5f16d755237ab7e9e58ddc32223580b` | 见 S Apache-2.0 license |
| `s100/ppocrv6_dict.txt` | `platforms/s/samples/vision/paddle_ocr/test_data/ppocrv6_dict.txt` | `b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d` | 见 S Apache-2.0 license |

图像作为 OpenCV BGR 输入；S100 字典按 UTF-8 每行一个 token 读取，再按原版
规则在首位加入 blank、末尾加入空格。
