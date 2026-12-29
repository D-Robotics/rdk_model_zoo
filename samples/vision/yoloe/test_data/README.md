English | [简体中文](README_cn.md)

# YOLOE test data

The v8s/m/l, 11s/m/l and 26n/s/m/l/x models share one PF vocabulary. Use the desk image to check the overlay before trying your own scene.

<a id="files"></a>
## Files

| File | Description |
| --- | --- |
| `banner_input_dog_20261103.png` | Example input |
| `office_desk.jpg` | Example input image |
| `classes.names` | 4585 classes in model class-ID order |
| `source_s11_result_figure.jpg` | Example result of the S100 quantized YOLOE-11s PF model over `office_desk.jpg` |
| `source_s26_result_figure.jpg` | Example result of the S100 quantized YOLOE-26n PF model over `office_desk.jpg` |

Evaluation needs a labeled dataset; use representative scene images for calibration.

<a id="source-license"></a>
## Image sources and licensing

Both inputs come from this YOLOE sample. The S100 examples use `office_desk.jpg`.

The inputs have no separate photographer credits or redistribution terms here. Verify image rights before redistribution.

<a id="run"></a>
## Run the sample

After [model preparation](../model/README.md), run the X5 example from the repository root.

```bash
bash samples/vision/yoloe/runtime/python/run.sh --target x5 --variant 11s
```

The default overlay is `samples/vision/yoloe/outputs/result.jpg`. Use `--test-img` to change the image or `--no-save` to skip file output. See the [Python](../runtime/python/README.md) and [C++](../runtime/cpp/README.md) guides for other boards.
