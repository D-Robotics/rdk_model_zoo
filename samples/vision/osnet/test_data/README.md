English | [简体中文](README_cn.md)

# OSNet fixed inputs

<a id="inputs"></a>
## Inputs

No Market1501 images are committed. model/download.py --fixtures prepares a private images.dat containing decoded RGB crops and signed-planar reference bytes, an ordered manifest, and matching 32×512 float references. The Python default reads the first crop; the C++ launcher checks all 32. A user image can instead be passed via --test-img.

For [S-series models](../model/README.md), use the Python SDK to capture raw features for each crop with the matching HBM. Save them in fixture order as `<variant>.f32`. See [S-series evaluation](../evaluator/S_SERIES.md).
