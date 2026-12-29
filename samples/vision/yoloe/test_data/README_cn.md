[English](README.md) | 简体中文

# YOLOE 测试数据

v8s/m/l、11s/m/l 和 26n/s/m/l/x 共用一份 PF 词表。可先用桌面样图查看分割效果，再换成自己的场景。

<a id="files"></a>
## 文件说明

| 文件 | 说明 |
| --- | --- |
| `banner_input_dog_20261103.png` | 示例输入 |
| `office_desk.jpg` | 示例输入图片 |
| `classes.names` | 4585 个类别，按模型类别 ID 顺序排列 |
| `source_s11_result_figure.jpg` | S100 量化 YOLOE-11s PF 模型在 `office_desk.jpg` 上的示例结果图 |
| `source_s26_result_figure.jpg` | S100 量化 YOLOE-26n PF 模型在 `office_desk.jpg` 上的示例结果图 |

评估需使用带标注的数据集；标定请使用代表性场景图片。

<a id="source-license"></a>
## 图片来源与许可

两张输入图来自本仓库的 YOLOE 示例。S100 结果图使用 `office_desk.jpg`。

样图未单列摄影者和再分发许可，对外使用前请确认图片授权。

<a id="run"></a>
## 运行入口

按[模型说明](../model/README_cn.md)准备好模型后，在 X5 仓库根目录运行示例。

```bash
bash samples/vision/yoloe/runtime/python/run.sh --target x5 --variant 11s
```

默认叠加图位于 `samples/vision/yoloe/outputs/result.jpg`。用 `--test-img` 更换输入，或加 `--no-save` 跳过文件写入。

其他板卡的运行方法见 [Python 指南](../runtime/python/README_cn.md)和 [C++ 指南](../runtime/cpp/README_cn.md)。
