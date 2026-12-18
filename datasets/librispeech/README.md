English | [简体中文](README_cn.md)

# LibriSpeech

LibriSpeech contains English audiobook readings paired with reference transcripts. The Wav2Vec2 board benchmark uses the `test-clean` split, distributed as 16 kHz mono FLAC files. Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur released the corpus under CC BY 4.0. [OpenSLR SLR12](https://www.openslr.org/12/) · [License](https://creativecommons.org/licenses/by/4.0/)

## Download on the board

The archive is approximately 331 MiB. The following commands download it to the board, verify the published MD5 digest and extract the test split. [Official checksums](https://www.openslr.org/resources/12/md5sum.txt)

```bash
mkdir -p "$HOME/datasets/openslr-12"
cd "$HOME/datasets/openslr-12"
curl -fL -C - -o test-clean.tar.gz https://www.openslr.org/resources/12/test-clean.tar.gz
printf '%s  %s\n' 32fa31d27d2e1cad72775fee3f4849a9 test-clean.tar.gz | md5sum -c - && tar -xzf test-clean.tar.gz
```

## Extracted files

The evaluator reads the original speaker and chapter directories. For example, the recording below is scored against the line starting with `1089-134686-0001` in the chapter transcript. [Run the Wav2Vec2 board benchmark](../../samples/speech/wav2vec2/evaluator/README.md)

```text
LibriSpeech/test-clean/1089/134686/
|-- 1089-134686-0001.flac    # Audio for one utterance
`-- 1089-134686.trans.txt    # Utterance IDs and reference text for this chapter
```
