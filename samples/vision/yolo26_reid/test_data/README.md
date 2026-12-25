English | [简体中文](README_cn.md)

# YOLO26 ReID · Test Data

<a id="overview"></a>
## Example input

- `person.jpg`: single-person BGR crop used as the default `--test-img` input for quick verification of Python and C++ inference.

Run from the sample directory (`samples/vision/yolo26_reid`) after preparing a model for the target board:

```bash
bash model/download.sh --target x5
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/person.jpg --no-save
```
