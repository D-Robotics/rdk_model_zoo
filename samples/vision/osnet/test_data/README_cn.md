[English](README.md) | 简体中文

# OSNet 固定输入

<a id="inputs"></a>
## 输入

不提交 Market1501 图像。model/download.py --fixtures 准备私有 images.dat，包含已解码 RGB 人体块及有符号平面参考字节，另有顺序清单和匹配的 32×512 浮点参考。Python 默认读首图，C++ 启动入口检查全部 32 个；也可用 --test-img 提供自有图像。

使用 [S 系列模型](../model/README_cn.md)时，用对应 HBM 和 Python SDK 逐图采集原始特征，按固定输入顺序保存为 `<variant>.f32`。详见 [S 系列评测](../evaluator/S_SERIES_cn.md)。
