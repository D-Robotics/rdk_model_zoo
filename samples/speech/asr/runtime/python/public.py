# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Pinned Chinese XLSR53 CTC recognition with independent masked windows."""
import argparse
import json
from math import gcd
from pathlib import Path

import numpy as np

from utils.py_utils.assets import sha256_file
from utils.py_utils.converted_featuremap import Runner, select
from .asr import decode_logits
from .public_preprocess import SAMPLES, feature_frames, prepare_waveform
from .spec import SAMPLE_DIR, load_vocabulary

VARIANT = "xlsr53-zh3503-30k-mask-r02"


def audio_windows(path):
    """Read bounded real audio blocks and explicitly resample each to 16kHz."""
    import soundfile as sf
    from scipy.signal import resample_poly

    with sf.SoundFile(path) as stream:
        rate = int(stream.samplerate)
        if rate <= 0 or stream.frames <= 0:
            raise ValueError("Expected a nonempty audio file with a valid sample rate")
        # Floor keeps the resampled block within the fixed graph window.
        size = max(1, SAMPLES * rate // 16000)
        start = 0
        while True:
            raw = stream.read(size, dtype="float32", always_2d=True)
            if not len(raw):
                break
            if not np.isfinite(raw).all():
                raise ValueError("Nonfinite audio")
            mono = raw.mean(axis=1)
            if rate != 16000:
                factor = gcd(rate, 16000)
                mono = resample_poly(mono, 16000 // factor, rate // factor).astype(np.float32)
            if not 0 < len(mono) <= SAMPLES:
                raise ValueError("Resampled chunk exceeds the fixed source contract")
            # Report offsets in original frames even after resampling.
            yield mono, {
                "source_start": start,
                "source_samples": len(raw),
                "source_rate": rate,
            }
            start += len(raw)


def transcribe(path, runner, vocabulary, *, raw_dir=None):
    """Decode all valid frames, retaining complete raw logits when requested."""
    if raw_dir is not None:
        raw_dir = Path(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for index, (mono, source) in enumerate(audio_windows(path)):
        frames = feature_frames(len(mono))
        row = {
            **source,
            "index": index,
            "valid_samples": len(mono),
            "valid_frames": frames,
        }
        if frames == 0:
            # No receptive field can fit, but these source samples are accounted for.
            row.update(text="", inference="no-valid-feature-frame")
        else:
            outputs = runner(prepare_waveform(mono))
            if set(outputs) != {"logits"}:
                raise ValueError("Expected the complete CTC logits head")
            logits = outputs["logits"]
            if (
                logits.shape != (1, 93, 3503)
                or logits.dtype != np.float32
                or not np.isfinite(logits).all()
            ):
                raise ValueError("Expected all finite F32 [1,93,3503] raw logits")
            # Exclude padded frames from decoding but retain the full raw head.
            row.update(
                text=decode_logits(logits[:, :frames], vocabulary, mode="ctc"),
                inference="completed",
            )
            if raw_dir is not None:
                raw_path = raw_dir / f"chunk-{index:06d}.npz"
                np.savez(raw_path, logits=logits)
                row["raw_logits"] = str(raw_path)
        records.append(row)
    return {
        "text": "".join(row["text"] for row in records),
        "chunks": records,
        "source_samples": sum(row["source_samples"] for row in records),
        "scope": "Independent 30000-sample windows; no overlapping context or language-model decoding",
    }


def main(argv=None):
    """Run the masked S100 model or inspect its registered input profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["s100"], default="s100")
    parser.add_argument("--variant", default=VARIANT)
    parser.add_argument("--asset-id")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--audio-file", type=Path, default=SAMPLE_DIR / "test_data/chi_sound.wav")
    parser.add_argument("--vocab-file", type=Path, default=SAMPLE_DIR / "test_data/vocab.json")
    parser.add_argument("--backend", choices=["board", "source-onnx"], default="board")
    parser.add_argument("--source-onnx", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/asr-public"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    selection = select(
        SAMPLE_DIR, args.target, args.variant, asset_id=args.asset_id, model_path=args.model_path
    )
    if args.dry_run:
        print(json.dumps({"asset_id": selection.asset.reference, "profile": selection.profile}))
        return 0

    # Reserve a fresh destination before initializing the inference backend.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    runner = Runner(selection, backend=args.backend, source_onnx=args.source_onnx)
    report = transcribe(
        args.audio_file,
        runner,
        load_vocabulary(args.vocab_file),
        raw_dir=args.output_dir / "raw",
    )
    report.update(
        backend=args.backend,
        asset_id=selection.asset.reference,
        audio_sha256=sha256_file(args.audio_file),
        variant=args.variant,
    )
    (args.output_dir / "transcript.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
