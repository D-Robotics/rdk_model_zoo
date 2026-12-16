# Copyright (c) 2026 D-Robotics Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Audio loading, log-Mel features and token constants for Whisper Tiny."""

from __future__ import annotations

import numpy as np

from utils.py_utils import audio_utils

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
CHUNK_LENGTH = 30
N_SAMPLES = CHUNK_LENGTH * SAMPLE_RATE
MAX_MEL_FRAMES = 3000

END_TOKEN = 50257
TASK_EN = 50259
TASK_ZH = 50260
SOT = 50258
TRANSCRIBE = 50359
NO_TIMESTAMPS = 50363


def load_audio(audio_path: str, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load and fit audio to the Whisper encoder's input length.

    Args:
        audio_path: Path to an audio recording.
        target_sr: Output sample rate in hertz. Whisper expects 16 kHz.

    Returns:
        A mono float32 waveform of N_SAMPLES samples.
    """
    return audio_utils.load_waveform(audio_path, target_sr, N_SAMPLES)


def mel_filterbank(filters_path=None) -> np.ndarray:
    """Build Whisper Tiny's area-normalized Slaney triangular filters.

    Args:
        filters_path: Optional text file with custom weights in row-major order.

    Returns:
        Float32 matrix (80, 201) for 16 kHz audio and a 400-point real FFT.

    Raises:
        ValueError: If custom weights have the wrong size or nonfinite values.
    """
    if filters_path is not None:
        weights = np.loadtxt(filters_path, dtype=np.float32)
        if not np.isfinite(weights).all():
            raise ValueError("Mel filter weights must be finite")
        return weights.reshape(N_MELS, N_FFT // 2 + 1)

    # Slaney's scale is linear below 1 kHz and logarithmic above it.
    log_step = np.log(6.4) / 27.0
    max_mel = 15.0 + np.log(SAMPLE_RATE / 2000.0) / log_step
    mel = np.linspace(0.0, max_mel, N_MELS + 2)
    edges = mel * (200.0 / 3)
    high = mel >= 15.0
    edges[high] = 1000.0 * np.exp(log_step * (mel[high] - 15.0))
    frequencies = np.fft.rfftfreq(N_FFT, 1.0 / SAMPLE_RATE)
    ramps = edges[:, None] - frequencies[None, :]
    widths = np.diff(edges)[:, None]
    rising = -ramps[:-2] / widths[:-1]
    falling = ramps[2:] / widths[1:]
    weights = np.maximum(0.0, np.minimum(rising, falling)).astype(np.float32)
    weights *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    return weights


def log_mel_spectrogram(
    audio: np.ndarray,
    mel_filters: np.ndarray,
) -> np.ndarray:
    """Compute Whisper log-Mel features with a periodic Hann window.

    Args:
        audio: Mono 16 kHz waveform.
        mel_filters: Matrix of Mel weights with N_FFT // 2 + 1 columns.

    Returns:
        A float32 matrix indexed by Mel channel and time frame.
    """
    audio = np.asarray(audio, dtype=np.float32)
    padded = np.pad(audio, N_FFT // 2, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)
    frames = windows[::HOP_LENGTH][:-1]
    window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    spectrum = np.fft.rfft(frames * window, axis=-1)
    power = np.abs(spectrum).astype(np.float32)**2
    mel = np.einsum("mf,tf->mt", mel_filters, power)
    log_spec = np.log10(np.maximum(mel, 1e-10))
    return (np.maximum(log_spec, log_spec.max() - 8.0) + 4.0) / 4.0


def encoder_input(audio: np.ndarray, mel_filters: np.ndarray) -> np.ndarray:
    """Build the fixed-size input used for both X5 calibration and inference.

    Args:
        audio: Mono 16 kHz waveform of any length.
        mel_filters: The encoder's (80, 201) Mel filterbank.

    Returns:
        A float32 tensor of shape (1, 80, 3000, 1).
    """
    waveform = audio_utils.fit_waveform(audio, N_SAMPLES)
    mel = log_mel_spectrogram(waveform, mel_filters)
    return mel[np.newaxis, :, :, np.newaxis]
