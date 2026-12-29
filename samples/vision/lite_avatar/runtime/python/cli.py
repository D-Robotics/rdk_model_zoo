# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Parse LiteAvatar options, report model selection and deliver video.

The CLI re-exports the lightweight model selection API from ``spec.py``.
Listing and dry runs need neither NumPy nor a board SDK. During rendering,
a worker drives the hardware H.264 encoder over a shared-memory ring and
FFmpeg muxes the encoded video with the input audio.
"""

from __future__ import annotations

import argparse
import mmap
import os
import queue
import re
import shutil
import signal as process_signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from samples.vision.lite_avatar.runtime.python.spec import (
    ALL_FILENAMES as ALL_FILENAMES,
    FILENAMES,
    LOCAL_DIGESTS,
    PUBLISHED_TARGETS,
    SAMPLE_DIR,
    STAGES,
    Selection,
    load_local_hash_manifest,
    missing_models,
    resolve_selections,
)

#: Video encoders this sample can drive.  ``hardware`` is the VPU H.264
#: encoder, verified on S100, S100P and S600.
ENCODERS = ("auto", "hardware")


def resolve_selections_for(args):
    """Resolve the four stage selections for the parsed arguments.

    The model-free listing mode defaults an ``auto`` target to listing every
    published set; host dry-run requires the explicit target because no board
    detection happens there.
    """

    target = args.target
    if target == "auto" and args.dry_run:
        raise ValueError(
            "Host dry-run requires an explicit --target "
            f"(one of {', '.join(PUBLISHED_TARGETS)})"
        )
    return resolve_selections(
        target,
        model_dir=args.model_dir,
        local_hashes=(
            load_local_hash_manifest(args.models_manifest)
            if args.models_manifest
            else None
        ),
    )


def resolve_encoder(value, target):
    """Map the encoder choice to a concrete writer for one target.

    Video encoding is hardware-only (the S-series VPU H.264 encoder,
    verified on S100, S100P and S600); there is deliberately no software
    video codec in the runtime.  ``auto`` and ``hardware`` are equivalent on
    the published targets; any other pairing is an explicit error.
    """

    if value not in ENCODERS:
        raise ValueError(f"--encoder must be one of {ENCODERS}")
    if target not in ("s100", "s100p", "s600"):
        raise ValueError(
            f"LiteAvatar publishes s100, s100p and s600 builds; target "
            f"{target!r} has no video encoder"
        )
    return "hardware"


# ======================================================================
# Argument parsing and validation.
# ======================================================================


def build_parser():
    """Build the SDK-free parser for the LiteAvatar entry."""

    parser = argparse.ArgumentParser(
        description="LiteAvatar: render an audio-driven talking-avatar video "
        "from a whole audio clip (offline, no live capture)."
    )
    parser.add_argument(
        "--target",
        choices=("auto", "x5", "s100", "s100p", "s600"),
        default="auto",
        help="Execution target (auto, x5, s100, s100p or s600); LiteAvatar "
        "publishes s100, s100p and s600 builds.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--list-models",
        action="store_true",
        help="List manifest-backed asset references without board access.",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve/check the four-model selection without loading an SDK.",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        help="Input WAV (any sample rate; first channel of stereo is used).",
    )
    parser.add_argument(
        "--avatar-data",
        type=Path,
        default=SAMPLE_DIR / "test_data" / "preload",
        help="Avatar data directory (prepared bg_video.h264 + bg_video.json, "
        "face_box.txt, ref_frames/; see README for one-time host prep).",
    )
    parser.add_argument(
        "--cmvn-path",
        type=Path,
        default=SAMPLE_DIR / "model" / "am.mvn",
        help="CMVN file for the audio frontend (pinned am.mvn).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/lite_avatar/avatar.mp4"),
        help="Output video path.",
    )
    parser.add_argument(
        "--encoder",
        choices=ENCODERS,
        default="auto",
        help="Video encoder: hardware H.264 on the board VPU (auto selects "
        "it; there is no software video codec in the runtime).",
    )
    parser.add_argument(
        "--no-encode",
        action="store_true",
        help="Skip video writing entirely (renderer-only run).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="Directory holding the manifest-relative model paths.",
    )
    parser.add_argument(
        "--models-manifest",
        type=Path,
        help="JSON {filename: sha256} manifest identifying local rebuilds.",
    )
    parser.add_argument(
        "--priority",
        type=int,
        help="Runtime scheduling priority (0-255).",
    )
    parser.add_argument(
        "--bpu-cores",
        nargs="+",
        type=int,
        help="Runtime BPU core indexes.",
    )
    return parser


def normalize_args(args) -> None:
    """Validate flag combinations and expand path arguments in place."""

    if args.priority is not None and not 0 <= args.priority <= 255:
        raise ValueError("priority must be in [0,255]")
    if args.bpu_cores is not None and (
        not args.bpu_cores or any(core < 0 for core in args.bpu_cores)
    ):
        raise ValueError("bpu-cores must be nonnegative")
    if args.no_encode and args.encoder != "auto":
        raise ValueError("--no-encode skips video writing; do not pass --encoder")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    if args.list_models or args.dry_run:
        return
    if args.audio is None:
        raise ValueError("--audio is required for a real run")
    if not args.audio.is_file():
        raise ValueError(f"Missing audio file: {args.audio}")


def read_audio(path):
    """Return (float32 waveform, sample rate) exactly as the source loaded."""

    import soundfile as sf

    data, sample_rate = sf.read(str(path))
    import numpy as np

    return np.asarray(data, dtype=np.float32), int(sample_rate)


# ======================================================================
# Model-free listing and dry-run rendering.
# ======================================================================


def print_model_list(target, *, model_dir=None) -> int:
    """Print the manifest-backed references for ``target`` (SDK-free).

    ``auto`` lists every published target's four-model set — there is no
    board to detect in this mode.  ``model_dir`` overrides where the
    artifacts are looked for (tests point it at an empty directory).
    """

    targets = PUBLISHED_TARGETS if target == "auto" else (target,)
    print("Manifest-backed LiteAvatar asset references:")
    for index, listed in enumerate(targets):
        if index:
            print()
        print(f"[{listed}]")
        try:
            selections = resolve_selections(listed, model_dir=model_dir)
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        for selection in selections:
            asset = selection.asset
            digest = asset.sha256 or "<no digest>"
            state = "present" if selection.model_path.is_file() else "missing (prepare locally)"
            print(f"  asset_id: {asset.reference}")
            print(f"    stage: {selection.stage}")
            print(f"    filename: {asset.filename}")
            print(f"    format: {asset.format}")
            print(f"    sha256: {digest}")
            print(f"    local: {selection.model_path} [{state}]")
    print("Availability is manual: prepare the artifacts per model/README.md.")
    return 0


def print_resolution(args, selections) -> int:
    """Print the concrete four-model selection without loading an SDK."""

    print("Selection:")
    for selection in selections:
        print(f"  stage: {selection.stage}")
        print(f"    target: {selection.target}")
        print(f"    asset_id: {selection.asset.reference}")
        print(f"    model_path: {selection.model_path}")
        print(f"    model_path_exists: {selection.model_path.is_file()}")
    missing = missing_models(selections)
    if missing:
        print("Missing artifacts (prepare per model/README.md):")
        for path in missing:
            print(f"  {path}")
    print("No model is downloaded and no SDK is loaded.")
    return 0 if not missing else 1


# ======================================================================
# Video writer: the hardware H.264 ring (a worker process owns the VPU
# encoder; FFmpeg only remuxes with video copied).  There is no software
# video encoder in the runtime.
# ======================================================================


class HardwareVideoWriter:
    """S-series hardware H.264 ring: a worker process owns the encoder.

    A bounded shared-memory ring separates encoding from the renderer's
    GIL.  The worker acknowledges each consumed slot (``ACK <index>``); a
    slot is reused only after its ACK, never overwritten speculatively.
    """

    SLOTS = 4
    INIT_TIMEOUT = 15
    ACK_TIMEOUT = 10
    CLOSE_TIMEOUT = 40

    def __init__(self, path, audio, width, height, *, worker_command=None, ring_dir="/dev/shm"):
        import numpy as np

        self.path = str(path)
        self.encoded_at = None
        self._done = False
        self.file = tempfile.NamedTemporaryFile(
            prefix="lite-avatar-", suffix=".ring", dir=ring_dir, delete=False
        )
        self.file.truncate(self.SLOTS * width * height * 3)
        self.mapping = mmap.mmap(self.file.fileno(), 0)
        self.ring = np.ndarray(
            (self.SLOTS, height, width, 3), np.uint8, buffer=self.mapping
        )
        self.free = queue.Queue(maxsize=self.SLOTS)
        for index in range(self.SLOTS):
            self.free.put(index)
        self.ready = threading.Event()
        self.started = False
        self.done = False
        self.log = open(f"{path}.encoder.log", "w")
        try:
            self.proc = subprocess.Popen(
                worker_command
                or [
                    sys.executable,
                    str(Path(__file__).resolve().parent / "media_worker.py"),
                    "--ring", self.file.name,
                    "--width", str(width),
                    "--height", str(height),
                    "--slots", str(self.SLOTS),
                    "--output", str(path),
                    "--audio", str(audio),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except BaseException:
            self._release()
            raise
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        if (
            not self.ready.wait(timeout=self.INIT_TIMEOUT)
            or not self.started
            or self.proc.poll() is not None
        ):
            self.abort()
            raise RuntimeError("Hardware encoder worker did not initialize")

    def _read(self):
        for line in self.proc.stdout:
            # The native codec writes ANSI reset codes without a newline.
            line = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line)
            if line.strip() == "READY":
                self.started = True
                self.ready.set()
            elif line.startswith("ACK "):
                self.free.put(int(line[4:]))
            elif line.strip() == "DONE":
                self.done = True
            elif line.startswith("ENCODED "):
                self.encoded_at = float(line[8:])
            else:
                self.log.write(line)
                self.log.flush()
        self.ready.set()

    def _acquire(self):
        deadline = time.perf_counter() + self.ACK_TIMEOUT
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"Hardware encoder worker exited: {self.proc.returncode}"
                )
            try:
                return self.free.get(timeout=0.1)
            except queue.Empty:
                if time.perf_counter() >= deadline:
                    raise TimeoutError(
                        "Hardware encoder did not acknowledge a frame within "
                        f"{self.ACK_TIMEOUT} seconds"
                    )

    def _send(self, index):
        try:
            self.proc.stdin.write(f"{index}\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            code = self.proc.poll()
            raise RuntimeError(
                f"Hardware encoder worker exited before consuming slot {index} "
                f"(exit {code})"
            ) from error

    def submit(self, frame):
        import numpy as np

        index = self._acquire()
        np.copyto(self.ring[index], frame)
        self._send(index)

    def render(self, result, index):
        """Render presentation frame ``index`` directly into a ring slot."""

        slot = self._acquire()
        result.render_frame(index, out=self.ring[slot])
        self._send(slot)

    def _release(self):
        """Drop the ring mapping/file and close pipes and the log exactly once."""

        self.ring = None
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None
        if not self.file.closed:
            self.file.close()
        proc = getattr(self, "proc", None)  # Popen may have failed to start
        if proc is not None:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except (BrokenPipeError, OSError):
                        pass
        try:
            os.unlink(self.file.name)
        except FileNotFoundError:
            pass
        if not self.log.closed:
            self.log.close()

    # Kept under the historical name for callers/tests already using it.
    def _cleanup(self):
        self._release()

    def close(self):
        if self._done:
            return
        try:
            try:
                self.proc.stdin.write("END\n")
                self.proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass  # worker already gone; wait() reports the real exit below
            try:
                # Allow the worker's 30-second remux timeout plus queue drain.
                code = self.proc.wait(timeout=self.CLOSE_TIMEOUT)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(
                    "Hardware encoder worker did not finish within "
                    f"{self.CLOSE_TIMEOUT} s"
                ) from error
            self.reader.join(timeout=2)
            self._release()
            self._done = True
            if code or not self.done:
                raise RuntimeError(
                    f"Hardware encoder worker failed: exit {code}, "
                    f"finished={self.done}"
                )
        except BaseException:
            self.abort()
            raise

    def abort(self):
        if self._done:
            return
        self._done = True
        try:
            os.killpg(self.proc.pid, process_signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            pass
        self.reader.join(timeout=2)
        self._release()
        # A run that aborted leaves no partial elementary stream behind (the
        # worker was killed before its remux could consume it); the encoder
        # log stays for diagnostics.
        try:
            os.unlink(f"{self.path}.h264")
        except OSError:
            pass


def make_writer(kind, path, audio, width, height):
    """Construct the requested writer; FFmpeg presence is checked first.

    The hardware writer is the only implementation; an unknown kind is an
    explicit error (never a silent fallback to a software encoder).
    """

    if kind != "hardware":
        raise ValueError(f"Unknown video writer kind: {kind!r}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg is required for video output (not on PATH)")
    return HardwareVideoWriter(path, audio, width, height)


def deliver_frames(result, writer) -> float:
    """Render every frame and drain the writer; abort on any failure.

    Hardware-writer runs render straight into the next free ring slot;
    other writers render an owned frame then submit it.  Any exception
    aborts the writer (bounded, idempotent cleanup) before propagating, so
    the original error is never masked by cleanup noise.  Returns the
    delivery wall time in seconds.
    """

    start = time.perf_counter()
    try:
        for index in range(result.frame_count):
            if writer is None:
                result.render_frame(index)
            elif isinstance(writer, HardwareVideoWriter):
                writer.render(result, index)
            else:
                writer.submit(result.render_frame(index))
        if writer is not None:
            writer.close()
    except BaseException:
        if writer is not None:
            writer.abort()
        raise
    return time.perf_counter() - start


def print_result(result, output_path, encoder_kind, seconds, encoded, timings=None) -> None:
    """Print the delivery summary for one finished render."""

    print(
        f"Rendered {result.frame_count} frames "
        f"({result.width}x{result.height} @ 30 fps) in {seconds:.2f}s "
        f"({result.frame_count / seconds:.2f} fps)"
    )
    if encoded:
        print(f"Video written: {output_path} (encoder: {encoder_kind})")
    else:
        print("Video writing skipped (--no-encode)")
    audio_seconds = (timings or {}).get("audio")
    renderer_seconds = (timings or {}).get("renderer_init")
    if audio_seconds is not None and renderer_seconds is not None:
        print(
            f"Offline phases: audio features+models {audio_seconds:.2f}s, "
            f"renderer init {renderer_seconds:.2f}s (excluded from the "
            "render rate above)"
        )


__all__ = [
    "ENCODERS",
    "FILENAMES",
    "HardwareVideoWriter",
    "LOCAL_DIGESTS",
    "STAGES",
    "SAMPLE_DIR",
    "Selection",
    "build_parser",
    "deliver_frames",
    "load_local_hash_manifest",
    "make_writer",
    "missing_models",
    "normalize_args",
    "print_model_list",
    "print_resolution",
    "print_result",
    "read_audio",
    "resolve_encoder",
    "resolve_selections",
]
