# DataComp B32 图搜文

在板端使用 DataComp 配置生成的 224×224 浮点输入图像模型。文本库包含按标注 ID 升序排列的 25,014 条 COCO 描述。运行前核对文本编码器和向量库摘要，确保与 Python 评测记录一致。

```bash
cmake -S . -B build -DYOLO_TARGET=s100 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build --output-on-failure
python3 -c "import numpy as np; np.load('texts.npy', allow_pickle=False).astype('<f4').tofile('texts.f32')"
build/clip_rank "$MODEL" "$IMAGE" texts.f32
build/clip_rank "$MODEL" "$IMAGE" texts.f32 1 stream1.json "$SOURCE_SHA" "$EXE_SHA"
build/clip_rank "$MODEL" "$IMAGE" texts.f32 2 stream2.json "$SOURCE_SHA" "$EXE_SHA"
```

程序输出余弦相似度最高的十条描述的行号，从零开始，相同分数按行号排序。计时从内存中的 BGR 图像开始，包含缩放、中心裁剪、RGB 转换、板端图像编码、L2 归一化和全库排序。文件读取和预计算文本向量的耗时单独统计。两路共享只读向量库，各自持有模型句柄和输入输出缓冲区。
