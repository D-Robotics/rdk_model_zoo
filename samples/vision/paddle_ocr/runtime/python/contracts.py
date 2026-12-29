# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""SDK-free tensor specifications, vocabulary loading and model pair types."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping, Optional

from utils.py_utils.runtime_meta import MetadataMismatchError as _SharedMetadataMismatchError


@dataclass(frozen=True)
class StageContract:
    """Static facts observed for one detector or recognizer artifact."""

    stage: Literal["detector", "recognizer"]
    asset_id: str
    target: str
    variant: str
    model_name: str
    input_names: tuple[str, ...]
    input_shapes: Mapping[str, tuple[int, ...]]
    input_dtypes: Mapping[str, str]
    runtime_input_shapes: Mapping[str, tuple[int, ...]]
    runtime_input_dtypes: Mapping[str, str]
    output_name: str
    output_shape: tuple[int, ...]
    output_dtype: str
    input_protocol: str
    output_semantics: str = "unverified_score_vector"


# The last two spaces occupy distinct CTC classes in the English model.
X5_ALPHABET = (
    "0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz"
    "{|}~!\"#$%&'()*+,-./  "
)


class BindingError(ValueError):
    """Base class for selection, metadata and tensor contract failures."""


class UnsupportedAssetError(BindingError):
    """The requested asset pair or target is unavailable."""


class MetadataMismatchError(BindingError, _SharedMetadataMismatchError):
    """A loaded model or runner tensor does not satisfy its bound contract."""


@dataclass(frozen=True)
class VocabularySpec:
    """Vocabulary identity and construction policy for a recognizer pair."""

    kind: Literal["fixed", "utf8_lines"]
    class_count: int
    source_path: Optional[Path] = None
    sha256: Optional[str] = None

    def load_tokens(self, path: Optional[str | Path] = None) -> tuple[str, ...]:
        """Load and validate the token table used by the bound recognizer."""

        if self.kind == "fixed":
            if self.class_count != len(X5_ALPHABET) + 1:
                raise BindingError("The fixed X5 vocabulary contract is inconsistent.")
            return ("blank",) + tuple(X5_ALPHABET)

        actual_path = Path(path).expanduser() if path is not None else self.source_path
        if actual_path is None:
            raise BindingError("The S100 vocabulary path is required.")
        if not actual_path.is_file():
            raise FileNotFoundError(f"vocabulary file not found: {actual_path}")
        raw = actual_path.read_bytes()
        observed = hashlib.sha256(raw).hexdigest()
        if self.sha256 is not None and observed != self.sha256.lower():
            raise BindingError(
                f"vocabulary SHA-256 mismatch for {actual_path}: {observed}"
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise BindingError(f"vocabulary is not valid UTF-8: {actual_path}") from exc
        # ``splitlines`` removes line terminators while keeping each source line
        # as one token.  The source entry prepends blank and appends one space.
        lines = tuple(text.splitlines())
        tokens = ("blank",) + lines + (" ",)
        if len(tokens) != self.class_count:
            raise BindingError(
                f"vocabulary class count {len(tokens)} does not match the bound "
                f"contract {self.class_count} for {actual_path}"
            )
        return tokens


@dataclass(frozen=True)
class OCRPair:
    """One detector/recognizer pair selected from existing manifest rows."""

    target: str
    variant: str
    detector_asset: str
    recognizer_asset: str
    detector: StageContract
    recognizer: StageContract
    detector_model_path: Path
    recognizer_model_path: Path
    vocabulary: VocabularySpec

    @property
    def det_model_path(self) -> Path:
        """Compatibility spelling for callers that use detector shorthand."""

        return self.detector_model_path

    @property
    def rec_model_path(self) -> Path:
        """Compatibility spelling for callers that use recognizer shorthand."""

        return self.recognizer_model_path

    @property
    def asset_ids(self) -> tuple[str, str]:
        """Return the ordered detector and recognizer qualified references."""

        return self.detector_asset, self.recognizer_asset
