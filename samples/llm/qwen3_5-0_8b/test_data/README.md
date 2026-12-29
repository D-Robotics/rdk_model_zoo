English | [简体中文](README_cn.md)

# Test pictures

Pictures for `runtime/cpp/run.sh see` and the chat window. Any JPEG or PNG works; each picture uses the BPU encoder whose shape is closest to its own.

## Directory structure

```text
test_data/
├── eagle.jpg    # 1280×853 photo of a bald eagle (landscape, uses the 576×352 encoder)
├── letter.jpg   # 900×1400 appointment letter (portrait, uses the 352×576 encoder)
├── README.md
└── README_cn.md
```

## Use

```bash
# cwd: samples/llm/qwen3_5-0_8b
./runtime/cpp/run.sh see test_data/eagle.jpg "What is in this picture?"
./runtime/cpp/run.sh see test_data/letter.jpg "When is my appointment, and what should I bring?"
```

For the letter the model should name Tuesday, March 9, 2:30 PM, room 214, the photo ID, the insurance card, the list of medicines and the six hours without food. It is a small model: it can add details that are not in the picture, and it gets simple time arithmetic wrong (asked when to stop eating, it has answered 1:30 PM instead of 8:30 AM).

## Sources

- `eagle.jpg`: Lisa Hupp, U.S. Fish and Wildlife Service, public domain.
- `letter.jpg`: made for this sample; the clinic and the names are fictional.
