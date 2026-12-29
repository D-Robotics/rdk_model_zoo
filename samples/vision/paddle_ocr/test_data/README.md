English | [简体中文](README_cn.md)

# Test data provenance

X5 uses `x5/paddleocr_test.jpg` by default. S boards use `s100/gt_2322.jpg`. See the [quick start](../README.md#quickstart).

## Directory structure

```text
test_data/
├── s100/  # Files for s100
├── x5/  # Files for x5
├── FangSong.ttf  # Font for C++ text rendering
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```


| File | Original source | SHA-256 | License/source note |
| --- | --- | --- | --- |
| `x5/paddleocr_test.jpg` | `platforms/x5/samples/vision/paddleocr/test_data/paddleocr_test.jpg` | `5b4a7fb523c7c459c8d3cec67480c1872cd7b3674b34505467420561ad8c577e` | Existing X5 sample; see X5 Apache-2.0 license |
| `s100/gt_2322.jpg` | `platforms/s/samples/vision/paddle_ocr/test_data/gt_2322.jpg` | `18a214e1c637fb3a53f71673c6f6a689b5f16d755237ab7e9e58ddc32223580b` | Existing S sample; see S Apache-2.0 license |
| `s100/ppocrv6_dict.txt` | `platforms/s/samples/vision/paddle_ocr/test_data/ppocrv6_dict.txt` | `b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d` | Existing S sample dictionary; see S Apache-2.0 license |

The two image files are used as BGR OpenCV inputs. The S100 dictionary is
decoded as UTF-8 with one source line per token, then the blank class is added
at index zero with the source-compatible trailing space.
