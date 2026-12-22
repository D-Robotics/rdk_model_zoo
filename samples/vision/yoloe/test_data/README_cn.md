[English](README.md) | 简体中文

# YOLOE 测试数据

v8s/m/l、11s/m/l、26n/s/m/l/x 共用同一份 PF 词表。普通推理加 `--no-save` 可跳过结果文件。

| 文件 | 说明 |
| --- | --- |
| `banner_input_dog_20261103.png` | 示例输入 |
| `office_desk.jpg` | 示例输入图片 |
| `classes.names` | 4585 个类别，按模型类别 ID 顺序排列 |
| `source_s11_result_figure.jpg` | S100 量化 YOLOE-11s PF 模型在 `office_desk.jpg` 上的示例结果图 |
| `source_s26_result_figure.jpg` | S100 量化 YOLOE-26n PF 模型在 `office_desk.jpg` 上的示例结果图 |
| `result.jpg` | 示例运行时写入的输出 |

评估需使用带标注的数据集；标定请使用代表性场景图片。
