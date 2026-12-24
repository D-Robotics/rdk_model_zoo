English | [简体中文](README_cn.md)

# YOLOE test data

The same PF vocabulary applies to v8s/m/l, 11s/m/l and 26n/s/m/l/x. Use `--no-save` to skip result files during normal inference.

<a id="files"></a>
## Files

| File | Description |
| --- | --- |
| `banner_input_dog_20261103.png` | Example input |
| `office_desk.jpg` | Example input image |
| `classes.names` | 4585 classes in model class-ID order |
| `source_s11_result_figure.jpg` | Example result of the S100 quantized YOLOE-11s PF model over `office_desk.jpg` |
| `source_s26_result_figure.jpg` | Example result of the S100 quantized YOLOE-26n PF model over `office_desk.jpg` |
| `result.jpg` | Runtime output written when the sample runs |

Evaluation needs a labeled dataset; use representative scene images for calibration.

<a id="source-license"></a>
## Image sources and licensing

The two inputs come from this repository’s YOLOE sample. The S100 result figures use `office_desk.jpg`. The sample lists no separate photographer credits or redistribution license for the inputs. Verify image rights before redistribution.

<a id="run"></a>
## Run the sample

Follow the [Python guide](../runtime/python/README.md) or [C++ guide](../runtime/cpp/README.md) to select a model and run the example.
