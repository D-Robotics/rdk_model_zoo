#!/usr/bin/env python3
"""Build the samples-only Model Zoo Web catalog."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from component_package import validate_components


ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = ROOT / "model_zoo_web"
DATA_ROOT = WEB_ROOT / "data"
BUILD_ROOT = WEB_ROOT / "build"
CATALOG_PATH = BUILD_ROOT / "catalog.json"
META_PATH = BUILD_ROOT / "catalog.meta.json"
OSS_HOST = "rdk-model-zoo.oss-cn-beijing.aliyuncs.com"
WEB_OSS_HOST = "model-zoo-web.oss-cn-beijing.aliyuncs.com"
ARCHIVE_BASE = f"https://{WEB_OSS_HOST}"
ARTIFACT_ROOTS = {
    OSS_HOST: "/models",
    WEB_OSS_HOST: "",
    "archive.d-robotics.cc": "/downloads/rdk_model_zoo_web",
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
# Samples live on develop; the Web branch does not have to carry their source. When a sample
# directory is absent from this checkout, it is verified against this git ref instead.
SAMPLE_REF_ENV = "MODEL_ZOO_SAMPLE_REF"
SAMPLE_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")
BUILD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SIZE_ORDER = {name: index for index, name in enumerate(("n", "s", "m", "l", "x"))}
PLATFORM_ORDER = {name: index for index, name in enumerate(("x5", "s100", "s100p", "s600"))}
KNOWN_PLATFORMS = set(PLATFORM_ORDER)
ACCURACY_SCHEMA_PATH = WEB_ROOT / "accuracy-metrics.json"
ACCURACY_SCHEMA = json.loads(ACCURACY_SCHEMA_PATH.read_text(encoding="utf-8"))
TASK_REGISTRY_PATH = WEB_ROOT / "task-registry.json"
TASK_REGISTRY = json.loads(TASK_REGISTRY_PATH.read_text(encoding="utf-8"))
TASK_FACET_IDS = {item["facet_id"] for item in TASK_REGISTRY["tasks"].values()}
# Pending records stay out of the released-artifact schema. Sourced facts use
# the names below (`sourced_benchmarks`, `documented_downloads`, `example_image`),
# each tied to a file at sample_revision. The released names stay forbidden so a
# placeholder cannot be mistaken for a published release.
PENDING_FORBIDDEN = (
    "accuracy", "performance", "artifact", "assets", "benchmarks", "cover",
)
OFFICIAL_LICENSE_URLS = {
    "Apache-2.0": "https://www.apache.org/licenses/LICENSE-2.0",
    "MIT": "https://opensource.org/license/mit",
    "BSD-2-Clause": "https://opensource.org/license/bsd-2-clause",
    "BSD-3-Clause": "https://opensource.org/license/bsd-3-clause",
    "GPL-2.0": "https://www.gnu.org/licenses/old-licenses/gpl-2.0.html",
    "GPL-3.0": "https://www.gnu.org/licenses/gpl-3.0.html",
    "LGPL-2.1": "https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html",
    "LGPL-3.0": "https://www.gnu.org/licenses/lgpl-3.0.html",
}
LICENSE_NAME_MARKERS = {
    "Apache-2.0": ("apache-2.0", "apache license, version 2.0", "apache license version 2.0"),
    "MIT": ("mit license",),
    "BSD-2-Clause": ("bsd 2-clause", "bsd-2-clause"),
    "BSD-3-Clause": ("bsd 3-clause", "bsd-3-clause"),
    "GPL-2.0": ("gpl-2.0", "gnu general public license version 2"),
    "GPL-3.0": ("gpl-3.0", "gnu general public license version 3"),
    "LGPL-2.1": ("lgpl-2.1",),
    "LGPL-3.0": ("lgpl-3.0",),
}
_BLOB_TEXT: dict[str, str] = {}


class CatalogError(ValueError):
    pass


def require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CatalogError(f"{label} must be a mapping")
    return value


def require_list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise CatalogError(f"{label} must be a non-empty list")
    return value


def require_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{label} must be a non-empty string")
    return value


def validate_localized_text(value: Any, label: str) -> None:
    localized = require_mapping(value, label)
    require_string(localized.get("zh"), f"{label}.zh")
    require_string(localized.get("en"), f"{label}.en")


def require_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CatalogError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise CatalogError(f"{label} must be finite")
    return number


def require_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CatalogError(f"{label} must be a positive integer")
    return value


def require_positive_number(value: Any, label: str) -> float:
    number = require_number(value, label)
    if number <= 0:
        raise CatalogError(f"{label} must be greater than zero")
    return number


def require_nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CatalogError(f"{label} must be a non-negative integer")
    return value


def _safe_samples_path(value: Any, label: str) -> str:
    sample_path = require_string(value, label)
    pure_path = PurePosixPath(sample_path)
    if pure_path.is_absolute() or ".." in pure_path.parts or not pure_path.parts or pure_path.parts[0] != "samples":
        raise CatalogError(f"{label} must be a safe path below samples/")
    return sample_path


def _git_ref() -> str:
    ref = os.environ.get(SAMPLE_REF_ENV, "")
    if ref and not SAMPLE_REF_RE.match(ref):
        raise CatalogError(f"{SAMPLE_REF_ENV} is not a plain git ref: {ref!r}")
    return ref


def _ls_tree(ref: str, relative_path: str) -> tuple[str, str] | None:
    listed = subprocess.run(
        ["git", "-C", str(ROOT), "ls-tree", ref, "--", relative_path],
        capture_output=True, text=True, check=False,
    )
    if listed.returncode != 0:
        return None
    lines = [line for line in listed.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        return None
    meta, _, listed_path = lines[0].partition("\t")
    if listed_path != relative_path:
        return None
    mode, object_type, _object_id = meta.split()
    return mode, object_type


def lookup_sample_entry(sample_path: str, label: str, revision: str | None = None) -> str:
    """Resolve pinned samples only in their commit; unpinned records retain the local/ref fallback."""
    if revision is not None:
        found = _ls_tree(revision, sample_path)
        if found == ("040000", "tree"):
            return "directory"
        if found == ("160000", "commit"):
            return "gitlink"
        raise CatalogError(f"{label} does not exist at pinned revision {revision}: {sample_path}")
    if (ROOT / sample_path).is_dir():
        return "directory"
    ref = _git_ref()
    if not ref:
        raise CatalogError(
            f"{label} does not exist: {sample_path} "
            f"(set {SAMPLE_REF_ENV} to a git ref such as origin/develop to verify it there)"
        )
    found = _ls_tree(ref, sample_path)
    if found == ("040000", "tree"):
        return "directory"
    if found == ("160000", "commit"):
        return "gitlink"
    raise CatalogError(f"{label} does not exist locally or in {ref}: {sample_path}")


def validate_sample_path(value: Any, label: str, revision: str | None = None) -> str:
    sample_path = _safe_samples_path(value, label)
    if lookup_sample_entry(sample_path, label, revision) != "directory":
        raise CatalogError(f"{label} is not a sample directory: {sample_path}")
    return sample_path


def validate_evidence_path(value: Any, label: str, revision: str | None = None) -> str:
    evidence = require_string(value, label)
    pure_path = PurePosixPath(evidence)
    if pure_path.is_absolute() or ".." in pure_path.parts or len(pure_path.parts) < 2:
        raise CatalogError(f"{label} must be a safe repository path")
    if not (evidence.startswith("docs/release/") or evidence.startswith("samples/")):
        raise CatalogError(f"{label} must point at docs/release/ or samples/")
    if revision is not None:
        found = _ls_tree(revision, evidence)
        if found is None or found[1] not in {"blob", "tree"}:
            raise CatalogError(f"{label} does not exist at pinned revision {revision}: {evidence}")
        return evidence
    if (ROOT / evidence).exists():
        return evidence
    ref = _git_ref()
    if not ref:
        raise CatalogError(
            f"{label} does not exist: {evidence} "
            f"(set {SAMPLE_REF_ENV} to a git ref such as origin/develop to verify it there)"
        )
    found = _ls_tree(ref, evidence)
    if found is None or found[1] not in {"blob", "tree"}:
        raise CatalogError(f"{label} does not exist locally or in {ref}: {evidence}")
    return evidence


def blob_text(relative_path: str, label: str, revision: str) -> str:
    """Text of a blob at the record's pinned revision, not the working tree."""
    cached = _BLOB_TEXT.get((revision, relative_path))
    if cached is not None:
        return cached
    found = _ls_tree(revision, relative_path)
    if found is None or found[1] != "blob":
        raise CatalogError(f"{label} is not a file at {revision}: {relative_path}")
    shown = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{revision}:{relative_path}"],
        capture_output=True, text=True, check=False,
    )
    if shown.returncode != 0:
        raise CatalogError(f"{label} could not be read from {revision}: {relative_path}")
    _BLOB_TEXT[(revision, relative_path)] = shown.stdout
    return shown.stdout


def _window_around(text: str, marker: str, span: int = 8000) -> str:
    index = text.find(marker)
    if index < 0:
        raise CatalogError(f"marker {marker!r} is not in the source file")
    window = text[index:index + span]
    # A benchmark id can sit a few kilobytes before the next list item. Do not
    # treat the next item's numbers as evidence for this one.
    boundary = window.find("\n  - id:", 1)
    if boundary > 0:
        window = window[:boundary]
    return window


def _require_in_text(needle: str, text: str, label: str) -> None:
    if needle not in text:
        raise CatalogError(f"{label} value {needle!r} is not in the source file")


def _number_in_text(value: Any, text: str, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CatalogError(f"{label} must be a number copied from the source file")
    if isinstance(value, float) and value.is_integer():
        candidates = {str(int(value)), str(value)}
    elif isinstance(value, float):
        compact = format(value, "f").rstrip("0").rstrip(".")
        candidates = {compact, str(value)}
    else:
        candidates = {str(value)}
    if not any(candidate in text for candidate in candidates):
        raise CatalogError(f"{label} value {value!r} is not in the source file")


def _require_https(value: Any, label: str) -> str:
    url = require_string(value, label)
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise CatalogError(f"{label} must be an absolute HTTPS URL")
    return url


def validate_commit(value: Any, label: str) -> str:
    revision = require_string(value, label)
    if not COMMIT_RE.fullmatch(revision):
        raise CatalogError(f"{label} must be a full 40-character commit SHA")
    kind = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "-t", revision],
        capture_output=True, text=True, check=False,
    )
    if kind.returncode != 0 or kind.stdout.strip() != "commit":
        raise CatalogError(f"{label} is not a commit in this repository: {revision}")
    return revision


def validate_artifact(
    artifact: dict[str, Any],
    *,
    source: str,
    family: str,
    task: str,
    size: str,
    platform: str,
    label: str,
    build_id: str | None = None,
    metadata_revision: int | None = None,
) -> str:
    url = require_string(artifact.get("url"), f"{label}.url")
    parsed = urlparse(url)
    root = ARTIFACT_ROOTS.get(parsed.netloc)
    if parsed.scheme != "https" or root is None or parsed.query or parsed.fragment:
        raise CatalogError(
            f"{label}.url must be a direct HTTPS URL on " + " or ".join(ARTIFACT_ROOTS)
        )
    filename = PurePosixPath(unquote(parsed.path)).name
    if parsed.netloc in {WEB_OSS_HOST, "archive.d-robotics.cc"}:
        expected_path = f"{root}/rdk_{platform}/{source}/{filename}"
    else:
        expected_path = f"{root}/{source}/{family}/{task}/{size}/{platform}/{filename}"
    allowed_paths = {expected_path}
    if isinstance(build_id, str) and BUILD_ID_RE.fullmatch(build_id):
        allowed_paths.add(
            f"{PurePosixPath(expected_path).parent}/rebuilds/{build_id}/{filename}"
        )
    if unquote(parsed.path) not in allowed_paths:
        raise CatalogError(f"{label}.url must use {expected_path}")

    sha256 = require_string(artifact.get("sha256"), f"{label}.sha256")
    if not SHA256_RE.fullmatch(sha256):
        raise CatalogError(f"{label}.sha256 must be 64 lowercase hexadecimal characters")
    size_bytes = artifact.get("size_bytes")
    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes <= 0:
        raise CatalogError(f"{label}.size_bytes must be a positive integer")

    model_base_url = url.rsplit("/", 1)[0]
    assets_root = (
        f"https://{parsed.netloc}{root}/assets/"
        if parsed.netloc in {WEB_OSS_HOST, "archive.d-robotics.cc"}
        else f"{ARCHIVE_BASE}/assets/"
    )
    base_url = (
        f"{assets_root}"
        f"rdk_{platform}/{source}/{PurePosixPath(filename).stem}"
    )
    if metadata_revision is not None:
        require_positive_int(metadata_revision, f"{label}.metadata_revision")
        base_url += f"/v{metadata_revision}"
    # Published OSS packages remain valid while their live Catalog migrates.
    if (metadata_revision is None and parsed.netloc == "rdk-model-zoo.oss-cn-beijing.aliyuncs.com"
            and artifact.get("release_manifest_url") == f"{model_base_url}/release.json"):
        base_url = model_base_url
    for field, expected_name in (
        ("release_manifest_url", "release.json"),
        ("checksums_url", "SHA256SUMS"),
    ):
        expected_url = f"{base_url}/{expected_name}"
        if artifact.get(field) != expected_url:
            raise CatalogError(f"{label}.{field} must be {expected_url}")
    return base_url


def validate_end_to_end_record(end_to_end: dict[str, Any], label: str, *, allow_incomplete_environment: bool = False) -> int:
    require_string(end_to_end.get("tool"), f"{label}.tool")
    require_string(end_to_end.get("implementation"), f"{label}.implementation")
    require_string(end_to_end.get("timing_scope"), f"{label}.timing_scope")
    pipeline_streams = require_positive_int(
        end_to_end.get("pipeline_streams"),
        f"{label}.pipeline_streams",
    )
    submission_threads = require_positive_int(
        end_to_end.get("runtime_submission_threads"),
        f"{label}.runtime_submission_threads",
    )
    if submission_threads != pipeline_streams:
        raise CatalogError(
            f"{label}.runtime_submission_threads must equal pipeline_streams"
        )
    cpu_thread_policy = require_string(
        end_to_end.get("cpu_thread_policy"),
        f"{label}.cpu_thread_policy",
    )
    if cpu_thread_policy not in {"all_online", "fixed"}:
        raise CatalogError(f"{label}.cpu_thread_policy must be all_online or fixed")
    online_cpu_threads = require_positive_int(
        end_to_end.get("online_cpu_threads"),
        f"{label}.online_cpu_threads",
    )
    cpu_backend = end_to_end.get("cpu_backend", "opencv")
    if cpu_backend == "native":
        workers = require_positive_int(end_to_end.get("cpu_worker_threads"), f"{label}.cpu_worker_threads")
        if cpu_thread_policy != "fixed" or workers != pipeline_streams:
            raise CatalogError(f"{label}: native pipeline requires fixed workers equal to pipeline_streams")
        if "opencv_threads" in end_to_end:
            raise CatalogError(f"{label}: native pipeline must omit opencv_threads")
    elif cpu_backend == "opencv":
        opencv_threads = require_positive_int(end_to_end.get("opencv_threads"), f"{label}.opencv_threads")
        if cpu_thread_policy == "all_online" and opencv_threads != online_cpu_threads:
            raise CatalogError(f"{label}.opencv_threads must equal online_cpu_threads for the all_online policy")
    else:
        raise CatalogError(f"{label}.cpu_backend must be opencv or native")
    require_string(end_to_end.get("cpu_governor"), f"{label}.cpu_governor")
    require_positive_number(
        end_to_end.get("cpu_frequency_mhz"),
        f"{label}.cpu_frequency_mhz",
    )
    if end_to_end.get("bpu_frequency_mhz") is None and allow_incomplete_environment:
        if end_to_end.get("measurement_status") != "measured" or end_to_end.get("environment_status") != "incomplete":
            raise CatalogError(f"{label}: an unknown BPU frequency requires a qualified measured record")
    else:
        require_positive_number(end_to_end.get("bpu_frequency_mhz"), f"{label}.bpu_frequency_mhz")
    require_nonnegative_int(
        end_to_end.get("warmup_frames_per_round"),
        f"{label}.warmup_frames_per_round",
    )
    rounds = require_positive_int(end_to_end.get("rounds"), f"{label}.rounds")
    frames_per_round = require_positive_int(
        end_to_end.get("frames_per_round"),
        f"{label}.frames_per_round",
    )

    metrics_label = f"{label}.metrics_ms"
    metrics = require_mapping(end_to_end.get("metrics_ms"), metrics_label)
    metric_means: dict[str, float] = {}
    for stage in ("preprocess", "runtime", "postprocess", "end_to_end"):
        metric_label = f"{metrics_label}.{stage}"
        metric = require_mapping(metrics.get(stage), metric_label)
        values = {
            field: require_number(metric.get(field), f"{metric_label}.{field}")
            for field in ("mean", "p50", "p95", "min", "max")
        }
        if min(values.values()) <= 0:
            raise CatalogError(f"{metric_label} values must be greater than zero")
        if not values["min"] <= values["p50"] <= values["p95"] <= values["max"]:
            raise CatalogError(f"{metric_label} percentiles must be ordered")
        if not values["min"] <= values["mean"] <= values["max"]:
            raise CatalogError(f"{metric_label}.mean must be within the observed range")
        metric_means[stage] = values["mean"]

    stage_sum = sum(metric_means[stage] for stage in ("preprocess", "runtime", "postprocess"))
    if not math.isclose(stage_sum, metric_means["end_to_end"], abs_tol=0.001):
        raise CatalogError(f"{metrics_label} stage means must sum to end_to_end.mean")
    throughput_fps = require_number(
        end_to_end.get("throughput_fps"),
        f"{label}.throughput_fps",
    )
    if throughput_fps <= 0:
        raise CatalogError(f"{label}.throughput_fps must be greater than zero")

    has_wall_evidence = (
        end_to_end.get("timed_frames") is not None
        or end_to_end.get("aggregate_wall_ms") is not None
    )
    if has_wall_evidence or pipeline_streams > 1:
        timed_frames = require_positive_int(
            end_to_end.get("timed_frames"),
            f"{label}.timed_frames",
        )
        expected_frames = pipeline_streams * frames_per_round * rounds
        if timed_frames != expected_frames:
            raise CatalogError(f"{label}.timed_frames must be {expected_frames}")
        aggregate_wall_ms = require_number(
            end_to_end.get("aggregate_wall_ms"),
            f"{label}.aggregate_wall_ms",
        )
        if aggregate_wall_ms <= 0:
            raise CatalogError(f"{label}.aggregate_wall_ms must be greater than zero")
        expected_fps = timed_frames * 1000.0 / aggregate_wall_ms
    else:
        expected_fps = 1000.0 / metric_means["end_to_end"]
    if not math.isclose(throughput_fps, expected_fps, rel_tol=0.001):
        raise CatalogError(f"{label}.throughput_fps does not match its timing evidence")
    return pipeline_streams


def validate_accuracy(value: Any, task: str, label: str) -> None:
    accuracy = require_mapping(value, label)
    require_string(accuracy.get("dataset"), f"{label}.dataset")
    require_string(accuracy.get("task"), f"{label}.task")
    require_positive_int(accuracy.get("images"), f"{label}.images")

    canonical_task = ACCURACY_SCHEMA.get("task_aliases", {}).get(task, task)
    profile = ACCURACY_SCHEMA.get("tasks", {}).get(canonical_task)
    if not isinstance(profile, dict):
        supported = ", ".join(sorted(ACCURACY_SCHEMA.get("tasks", {})))
        raise CatalogError(f"{label}: unsupported model task {task!r}; expected one of {supported}")

    scope = accuracy.get("evaluation_scope")
    if isinstance(scope, str) and scope in profile.get("scopes", {}):
        profile = profile["scopes"][scope]
    expected_dataset = profile.get("dataset")
    if expected_dataset and accuracy["dataset"] != expected_dataset:
        raise CatalogError(f"{label}.dataset must be {expected_dataset}")

    evaluation_scope = profile.get("evaluation_scope")
    if evaluation_scope:
        expected_scope = evaluation_scope["value"]
        actual_scope = require_string(accuracy.get("evaluation_scope"), f"{label}.evaluation_scope")
        if actual_scope != expected_scope:
            raise CatalogError(f"{label}.evaluation_scope must be {expected_scope}")

    for stage in ("float_onnx", "runtime"):
        stage_label = f"{label}.{stage}"
        stage_accuracy = require_mapping(accuracy.get(stage), stage_label)
        for field in profile["required"]:
            metric_label = f"{stage_label}.{field}"
            metric_value = require_number(stage_accuracy.get(field), metric_label)
            if not 0 <= metric_value <= 1:
                raise CatalogError(f"{metric_label} must be a ratio between 0 and 1")

    if "acceptance" not in accuracy:
        return
    acceptance = require_mapping(accuracy["acceptance"], f"{label}.acceptance")
    if acceptance.get("execution") != "completed" or acceptance.get("status") not in {"pass", "fail"}:
        raise CatalogError(f"{label}.acceptance must distinguish completed execution from pass/fail accuracy")
    for field in ("campaign", "job_id", "baseline_key"):
        require_string(acceptance.get(field), f"{label}.acceptance.{field}")
    require_positive_int(acceptance.get("policy_revision"), f"{label}.acceptance.policy_revision")
    _require_https(acceptance.get("report_url"), f"{label}.acceptance.report_url")
    thresholds = require_mapping(acceptance.get("thresholds"), f"{label}.acceptance.thresholds")
    def threshold(field: str) -> float:
        value = require_number(thresholds.get(field), f"{label}.acceptance.thresholds.{field}")
        if not 0 <= value <= 1:
            raise CatalogError(f"{label}.acceptance.thresholds.{field} must be a ratio between 0 and 1")
        return value
    reference, board = accuracy["float_onnx"], accuracy["runtime"]
    if canonical_task == "cls":
        limits = {field: threshold(f"max_{field}_drop") for field in ("top1", "top5")}
        passed = all(reference[field] - board[field] <= limits[field] + 1e-12
                     for field in ("top1", "top5"))
    elif canonical_task == "feature-matching":
        if accuracy["images"] != 696:
            raise CatalogError(f"{label} requires the complete HPatches evaluation (696 images)")
        limit = threshold("max_metric_drop")
        passed = all(reference[field] - board[field] <= limit + 1e-12 for field in profile["required"])
    elif canonical_task == "pose" and profile.get("evaluation_scope"):
        limit = threshold("max_ap_drop")
        passed = all(reference[field] - board[field] <= limit + 1e-12 for field in profile["required"])
    elif canonical_task == "detect":
        max_drop, min_retention = threshold("max_ap_drop"), threshold("min_ap_retention")
        passed = (reference["map_50_95"] > 0
                  and reference["map_50_95"] - board["map_50_95"] <= max_drop + 1e-12
                  and board["map_50_95"] / reference["map_50_95"] >= min_retention - 1e-12)
    else:
        raise CatalogError(f"{label}.acceptance has no threshold contract for task {canonical_task}")
    if acceptance["status"] != ("pass" if passed else "fail"):
        raise CatalogError(f"{label}.acceptance.status disagrees with its measured metrics and thresholds")


def _validate_pending_facts(record: dict[str, Any], relative_source: str) -> None:
    """Every optional fact must be a substring of the file it cites at sample_revision."""
    revision = require_string(record.get("sample_revision"), f"{relative_source}.sample_revision")
    def text_of(path: str, label: str) -> str:
        return blob_text(path, label, revision)
    upstream = record.get("upstream", [])
    if not isinstance(upstream, list):
        raise CatalogError(f"{relative_source}.upstream must be a list")
    seen_upstream: set[str] = set()
    for index, item in enumerate(upstream):
        label = f"{relative_source}.upstream[{index}]"
        entry = require_mapping(item, label)
        if set(entry) - {"kind", "name", "url", "source"}:
            raise CatalogError(f"{label} has unknown fields")
        if entry.get("kind") not in {"repository", "paper", "model-card"}:
            raise CatalogError(f"{label}.kind must be repository, paper, or model-card")
        require_string(entry.get("name"), f"{label}.name")
        url = _require_https(entry.get("url"), f"{label}.url")
        resource_path = urlparse(url).path.rstrip("/")
        if entry["kind"] == "repository" and (
            "/releases/download/" in resource_path
            or re.search(r"\.(?:pt|pth|onnx|bin|hbm|zip|tar\.gz)$", resource_path, re.IGNORECASE)
        ):
            raise CatalogError(f"{label}: repository links must not be weight or archive downloads")
        canonical_url = url.rstrip("/").removesuffix(".git")
        if canonical_url in seen_upstream:
            raise CatalogError(f"{label}: duplicate upstream URL {canonical_url}")
        seen_upstream.add(canonical_url)
        source = validate_evidence_path(entry.get("source"), f"{label}.source", revision)
        _require_in_text(url, text_of(source, f"{label}.source"), label)

    variants = record.get("published_variants", [])
    if not isinstance(variants, list):
        raise CatalogError(f"{relative_source}.published_variants must be a list")
    for index, item in enumerate(variants):
        label = f"{relative_source}.published_variants[{index}]"
        entry = require_mapping(item, label)
        if set(entry) - {"name", "source"}:
            raise CatalogError(f"{label} has unknown fields")
        name = require_string(entry.get("name"), f"{label}.name")
        source = validate_evidence_path(entry.get("source"), f"{label}.source", revision)
        _require_in_text(name, text_of(source, f"{label}.source"), label)

    configs = record.get("conversion_configs", [])
    if not isinstance(configs, list):
        raise CatalogError(f"{relative_source}.conversion_configs must be a list")
    for index, item in enumerate(configs):
        label = f"{relative_source}.conversion_configs[{index}]"
        entry = require_mapping(item, label)
        if set(entry) - {"path", "march", "runtime_input", "train_input", "train_layout", "resolution"}:
            raise CatalogError(f"{label} has unknown fields")
        path = validate_evidence_path(entry.get("path"), f"{label}.path", revision)
        text = text_of(path, f"{label}.path")
        for field in ("march", "runtime_input", "train_input", "train_layout"):
            if field in entry:
                _require_in_text(require_string(entry[field], f"{label}.{field}"), text, f"{label}.{field}")
        if "resolution" in entry:
            resolution = require_string(entry["resolution"], f"{label}.resolution")
            if resolution not in path and resolution not in text:
                raise CatalogError(f"{label}.resolution is not in the config path or file")

    inputs = record.get("inputs", [])
    if not isinstance(inputs, list):
        raise CatalogError(f"{relative_source}.inputs must be a list")
    for index, item in enumerate(inputs):
        label = f"{relative_source}.inputs[{index}]"
        entry = require_mapping(item, label)
        if set(entry) - {"platform", "shape", "layout", "format", "source", "source_id"}:
            raise CatalogError(f"{label} has unknown fields")
        platform = require_string(entry.get("platform"), f"{label}.platform")
        if platform not in KNOWN_PLATFORMS:
            raise CatalogError(f"{label}.platform must be one of {', '.join(sorted(KNOWN_PLATFORMS))}")
        source = validate_evidence_path(entry.get("source"), f"{label}.source", revision)
        source_id = require_string(entry.get("source_id"), f"{label}.source_id")
        window = _window_around(text_of(source, f"{label}.source"), source_id)
        for field in ("shape", "layout", "format"):
            if field in entry:
                _require_in_text(require_string(entry[field], f"{label}.{field}"), window, f"{label}.{field}")
        if not any(field in entry for field in ("shape", "layout", "format")):
            raise CatalogError(f"{label} must record a shape, layout, or format")

    usage = record.get("usage", [])
    if not isinstance(usage, list):
        raise CatalogError(f"{relative_source}.usage must be a list")
    for index, item in enumerate(usage):
        label = f"{relative_source}.usage[{index}]"
        entry = require_mapping(item, label)
        if set(entry) - {"source", "lines"}:
            raise CatalogError(f"{label} has unknown fields")
        source = validate_evidence_path(entry.get("source"), f"{label}.source", revision)
        text = text_of(source, f"{label}.source")
        lines = require_list(entry.get("lines"), f"{label}.lines")
        for line_index, line in enumerate(lines):
            command = require_string(line, f"{label}.lines[{line_index}]")
            _require_in_text(command, text, f"{label}.lines[{line_index}]")

    measurements = record.get("sourced_benchmarks", [])
    if not isinstance(measurements, list):
        raise CatalogError(f"{relative_source}.sourced_benchmarks must be a list")
    for index, item in enumerate(measurements):
        label = f"{relative_source}.sourced_benchmarks[{index}]"
        entry = require_mapping(item, label)
        if set(entry) - {"id", "platform", "variant", "metric", "value", "unit", "statistic", "condition", "source", "origin"}:
            raise CatalogError(f"{label} has unknown fields")
        platform = require_string(entry.get("platform"), f"{label}.platform")
        if platform not in KNOWN_PLATFORMS:
            raise CatalogError(f"{label}.platform must be one of {', '.join(sorted(KNOWN_PLATFORMS))}")
        metric = require_string(entry.get("metric"), f"{label}.metric")
        unit = require_string(entry.get("unit"), f"{label}.unit")
        source_id = require_string(entry.get("id"), f"{label}.id")
        source = validate_evidence_path(entry.get("source"), f"{label}.source", revision)
        window = _window_around(text_of(source, f"{label}.source"), source_id, span=20000)
        _require_in_text(metric, window, f"{label}.metric")
        _require_in_text(unit, window, f"{label}.unit")
        _number_in_text(entry.get("value"), window, f"{label}.value")
        for field in ("variant", "statistic", "condition"):
            if field in entry:
                _require_in_text(require_string(entry[field], f"{label}.{field}"), window, f"{label}.{field}")
        if "origin" in entry:
            validate_evidence_path(entry.get("origin"), f"{label}.origin", revision)

    downloads = record.get("documented_downloads", [])
    if not isinstance(downloads, list):
        raise CatalogError(f"{relative_source}.documented_downloads must be a list")
    for index, item in enumerate(downloads):
        label = f"{relative_source}.documented_downloads[{index}]"
        entry = require_mapping(item, label)
        if set(entry) - {"platform", "filename", "url", "format", "sha256", "source"}:
            raise CatalogError(f"{label} has unknown fields")
        platform = require_string(entry.get("platform"), f"{label}.platform")
        if platform not in KNOWN_PLATFORMS:
            raise CatalogError(f"{label}.platform must be one of {', '.join(sorted(KNOWN_PLATFORMS))}")
        filename = require_string(entry.get("filename"), f"{label}.filename")
        url = _require_https(entry.get("url"), f"{label}.url")
        source = validate_evidence_path(entry.get("source"), f"{label}.source", revision)
        text = text_of(source, f"{label}.source")
        _require_in_text(filename, text, f"{label}.filename")
        _require_in_text(url, text, f"{label}.url")
        if "format" in entry:
            _require_in_text(require_string(entry["format"], f"{label}.format"), text, f"{label}.format")
        if "sha256" in entry:
            digest = require_string(entry.get("sha256"), f"{label}.sha256")
            if not SHA256_RE.fullmatch(digest):
                raise CatalogError(f"{label}.sha256 must be 64 lowercase hexadecimal characters")
            _require_in_text(digest, text, f"{label}.sha256")

    if "example_image" in record:
        image = require_mapping(record.get("example_image"), f"{relative_source}.example_image")
        if set(image) - {"path", "source"}:
            raise CatalogError(f"{relative_source}.example_image has unknown fields")
        path = validate_evidence_path(image.get("path"), f"{relative_source}.example_image.path", revision)
        source = validate_evidence_path(image.get("source"), f"{relative_source}.example_image.source", revision)
        if path != source:
            raise CatalogError(f"{relative_source}.example_image.path and source must be the same blob")
        suffix = PurePosixPath(path).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".gif"}:
            raise CatalogError(f"{relative_source}.example_image.path must be an image")
        found = _ls_tree(revision, path)
        if found is None or found[1] != "blob":
            raise CatalogError(f"{relative_source}.example_image.path is not a file at {revision}: {path}")

    if "source_input" in record:
        entry = require_mapping(record.get("source_input"), f"{relative_source}.source_input")
        if set(entry) - {"format", "dtype", "layout", "shape", "source"}:
            raise CatalogError(f"{relative_source}.source_input has unknown fields")
        source = validate_evidence_path(entry.get("source"), f"{relative_source}.source_input.source", revision)
        text = text_of(source, f"{relative_source}.source_input.source")
        present = [field for field in ("format", "dtype", "layout", "shape") if field in entry]
        if not present:
            raise CatalogError(f"{relative_source}.source_input needs a sourced format, dtype, layout, or shape")
        for field in present:
            _require_in_text(require_string(entry[field], f"{relative_source}.source_input.{field}"), text, f"{relative_source}.source_input.{field}")

    if "hero_visual" in record:
        _validate_hero_visual(record, relative_source, revision, text_of)


def _hero_asset_path(value: Any, label: str, suffix: str) -> str:
    hero_file = require_string(value, label)
    hero_path = PurePosixPath(hero_file)
    if hero_path.is_absolute() or ".." in hero_path.parts or hero_path.parts[:4] != (
        "model_zoo_web", "release", "assets", "pending-heroes",
    ) or hero_path.suffix.lower() != suffix:
        raise CatalogError(f"{label} must be a {suffix} file under model_zoo_web/release/assets/pending-heroes/")
    if not (ROOT / hero_file).is_file():
        raise CatalogError(f"{label} is missing: {hero_file}")
    return hero_file


def _validate_inference_banner_receipt(payload: dict[str, Any], entry: dict[str, Any], label: str) -> None:
    """Bind a new model-output visualization to its input, all heads and image bytes."""
    if payload.get("schema_version") != 2 or payload.get("status") != "passed":
        raise CatalogError(f"{label} needs a passed version-2 inference receipt")
    if (payload.get("provider") != "CPUExecutionProvider" or payload.get("board_execution") != "not-run"
            or payload.get("dataset_accuracy") != "not-run"):
        raise CatalogError(f"{label} must retain its host-only inference scope")
    def source_digest(path):
        result = subprocess.run(["git", "show", f"{entry['commit']}:{path}"], cwd=ROOT, capture_output=True)
        if result.returncode:
            raise CatalogError(f"{label} source is absent from its inference revision: {path}")
        return hashlib.sha256(result.stdout).hexdigest()
    if payload.get("input_sha256") != source_digest(entry["input"]):
        raise CatalogError(f"{label} input hash differs from its inference revision")
    helpers = require_mapping(payload.get("native_helpers"), f"{label}.native_helpers")
    if not helpers:
        raise CatalogError(f"{label} must record native inference helpers")
    for path, digest in helpers.items():
        pure = PurePosixPath(path)
        if (pure.is_absolute() or ".." in pure.parts or pure.suffix != ".py"
                or not path.startswith(("samples/", "utils/py_utils/"))):
            raise CatalogError(f"{label} helper must be a native sample or shared Python source")
        if digest != source_digest(path):
            raise CatalogError(f"{label} helper hash differs from its inference revision")
    if payload.get('source') == '3dresnet':
        video = require_mapping(payload.get('video'), label+'.video')
        path = validate_evidence_path(video.get('input'), label+'.video.input', entry['commit'])
        if (not path.startswith('samples/vision/3dresnet/test_data/') or PurePosixPath(path).suffix != '.npy'
                or video.get('sha256') != source_digest(path) or video.get('shape') != [1,3,16,112,112]
                or video.get('dtype') != 'float32' or video.get('preview_frame') != 8
                or len(video.get('frame_sha256', [])) != 16 or len(set(video['frame_sha256'])) < 2):
            raise CatalogError(f"{label} requires its pinned complete temporal input and actual frame preview")
    graphs = require_mapping(payload.get("graphs"), f"{label}.graphs")
    metadata = require_mapping(payload.get("graph_io"), f"{label}.graph_io")
    if not graphs or set(graphs) != set(metadata):
        raise CatalogError(f"{label} must record every graph's output metadata")
    roles = ({"parta", "partb"} if payload.get("source") == "fasterrcnn" else
             {"image", "text"} if entry.get("kind") == "similarity-panel" else
             {"encoder", "decoder"} if entry.get("kind") == "prompt-mask-panel" else
             {"encoder", "predictor", "decoder"} if entry.get("kind") == "speech-transcript" and payload.get('source') != 'asr' else {"model"})
    if set(graphs) != roles:
        raise CatalogError(f"{label} must record every component of this task")
    expected = {}
    for role, graph in graphs.items():
        if not SHA256_RE.fullmatch(str(graph.get("sha256", ""))):
            raise CatalogError(f"{label} needs each exact source graph hash")
        outputs = metadata[role].get("outputs")
        if not isinstance(outputs, list) or not outputs:
            raise CatalogError(f"{label} needs every source output")
        for output in outputs:
            key = (role, output.get("name"))
            if key in expected:
                raise CatalogError(f"{label} repeats an output")
            expected[key] = output
    outputs = payload.get("forward_outputs")
    if not isinstance(outputs, list) or not outputs:
        raise CatalogError(f"{label} needs actual forward outputs")
    masked_asr = payload.get('source') == 'asr' and entry.get('kind') == 'speech-transcript'
    if masked_asr:
        chunks = require_list(require_mapping(payload.get('recognition'),label+'.recognition').get('chunks'),label+'.recognition.chunks')
        calls = {r.get('index') for r in chunks if r.get('inference') == 'completed'}
        if (not calls or any(type(i) is not int or i < 0 for i in calls)
                or [r.get('index') for r in chunks] != list(range(len(chunks)))):
            raise CatalogError(f'{label} needs every ordered real audio window')
        consumed = 0
        for chunk in chunks:
            count = chunk.get('valid_samples')
            if (type(count) is not int or not 0 < count <= 30000
                    or chunk.get('source_rate') != 16000 or chunk.get('source_samples') != count
                    or chunk.get('source_start') != consumed or not isinstance(chunk.get('text'),str)):
                raise CatalogError(f'{label} needs contiguous bounded real audio windows')
            frames = count
            for kernel,stride in zip((10,3,3,3,3,2,2),(5,2,2,2,2,2,2)):
                frames = (frames-kernel)//stride+1
            frames = max(0,frames)
            if (chunk.get('valid_frames') != frames
                    or chunk.get('inference') != ('completed' if frames else 'no-valid-feature-frame')
                    or (not frames and chunk['text'])):
                raise CatalogError(f'{label} CTC decoding must use the actual valid feature frames')
            consumed += count
        wanted = {(role,name,index) for role,name in expected for index in calls}
        actual = [(v.get('role'),v.get('name'),v.get('invocation')) for v in outputs]
        if len(actual) != len(wanted) or set(actual) != wanted:
            raise CatalogError(f'{label} must retain the complete logits from every audio window')
        if expected != {('model','logits'):{'name':'logits','shape':[1,93,3503],'dtype':'tensor(float)'}}:
            raise CatalogError(f'{label} requires the complete 3503-token ASR logits head')
        input_rows = metadata['model'].get('inputs')
        wanted_inputs = [{'name':name,'shape':[1,30000],'dtype':'tensor(float)'}
                         for name in ('waveform','attention_mask')]
        if input_rows != wanted_inputs:
            raise CatalogError(f'{label} requires waveform and real dynamic sample-mask inputs')
        feeds = require_list(payload.get('feeds'),label+'.feeds')
        if (len(feeds) != 2*len(calls)
                or {(v.get('name'),v.get('invocation')) for v in feeds}
                   != {(name,index) for name in ('waveform','attention_mask') for index in calls}
                or any(v.get('role')!='model' or v.get('shape')!=[1,30000]
                       or v.get('dtype')!='float32' or not SHA256_RE.fullmatch(str(v.get('sha256',''))) for v in feeds)):
            raise CatalogError(f'{label} must record both exact typed inputs for each window')
        recognition = payload['recognition']
        if (recognition.get('text') != ''.join(r.get('text','') for r in chunks)
                or recognition.get('source_samples') != sum(r.get('source_samples',0) for r in chunks)
                or recognition.get('source_samples') != payload.get('audio',{}).get('sample_count')):
            raise CatalogError(f'{label} transcription must account for the complete real audio')
    else:
        actual = [(v.get("role"), v.get("name")) for v in outputs]
        if len(actual) != len(expected) or set(actual) != set(expected):
            raise CatalogError(f"{label} forward outputs omit or repeat a source head")
    if payload.get('source') == 'siglip' and entry.get('kind') == 'feature-panel':
        wanted = {('model',name):{'name':name,'shape':shape,'dtype':'tensor(float)'}
                  for name,shape in [('pooler_output',[1,768]),('last_hidden_state',[1,196,768])]}
        if expected != wanted:
            raise CatalogError(f'{label} needs the trained pooler and all 196 patch features')
    for output in outputs:
        tensor = expected[(output["role"], output["name"])]
        declared = tensor["shape"]
        dtype = {"tensor(float)": "float32", "tensor(int64)": "int64"}.get(tensor.get("dtype"))
        if (dtype is None or output.get("dtype") != dtype or not SHA256_RE.fullmatch(str(output.get("sha256", "")))
                or not isinstance(output.get("shape"), list) or not output["shape"]
                or any(type(dim) is not int or dim <= 0 for dim in output["shape"])
                or len(output["shape"]) != len(declared)
                or any(isinstance(wanted, int) and observed != wanted
                       for observed, wanted in zip(output["shape"], declared))):
            raise CatalogError(f"{label} needs typed, shaped and hashed forward outputs")
    if entry.get("kind") == "similarity-panel":
        text_outputs = [v for v in outputs if v["role"] == "text"]
        prompts = payload.get("prompts")
        if (not isinstance(prompts, list) or not prompts or len(text_outputs) != 1
                or text_outputs[0]["shape"] != [len(prompts), 512]):
            raise CatalogError(f"{label} text features must match every supplied prompt")
    files = require_mapping(payload.get("files"), f"{label}.files")
    def verify_asset(relative, identity):
        path = ROOT / _hero_asset_path(relative, f"{label}.visualization_asset", Path(relative).suffix)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != identity.get("sha256") or len(data) != identity.get("size_bytes"):
            raise CatalogError(f"{label} rendered asset differs from its actual inference receipt")
    verify_asset(entry["file"], require_mapping(files.get("banner.webp"), f"{label}.banner"))
    if "result.png" in files:
        verify_asset(entry["file"].removesuffix(".webp")+"-result.png", files["result.png"])
    visualization = require_mapping(payload.get("visualization"), f"{label}.visualization")
    require_string(visualization.get("method"), f"{label}.visualization.method")


def _validate_host_float_hero(entry: dict[str, Any], label: str, revision: str) -> None:
    """Predictions come from a host run of the documented float checkpoint, stored beside the hero."""
    note = require_string(entry.get("note"), f"{label}.note")
    if "not board output" not in note or "Host float reference" not in note:
        raise CatalogError(f"{label}.note must say this is a host float reference, not board output")
    # A family cover keeps its actual inference revision when a later model
    # profile advances sample_revision. Never relabel the saved predictions.
    revision = validate_commit(entry.get("commit"), f"{label}.commit")
    model_url = require_string(entry.get("model_url"), f"{label}.model_url")
    if not model_url.startswith("https://"):
        raise CatalogError(f"{label}.model_url must be an https checkpoint URL")
    require_string(entry.get("model_file"), f"{label}.model_file")
    require_string(entry.get("framework"), f"{label}.framework")
    documented = validate_evidence_path(entry.get("documented_in"), f"{label}.documented_in", revision)
    found = _ls_tree(revision, documented)
    if found is None or found[1] != "blob":
        raise CatalogError(f"{label}.documented_in is not a file at {revision}: {documented}")
    source = _hero_asset_path(entry.get("predictions_source"), f"{label}.predictions_source", ".json")
    payload = json.loads((ROOT / source).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise CatalogError(f"{label}.predictions_source must be a JSON object")
    for key in ("model_url", "model_file", "input", "framework", "commit", "runtime"):
        if payload.get(key) != entry.get(key):
            raise CatalogError(f"{label}.{key} does not match the inference record")
    if payload.get("runtime") != "host-float-reference":
        raise CatalogError(f"{label} inference record must be host-float-reference")
    if entry.get("inference_receipt_version", payload.get("schema_version")) != payload.get("schema_version"):
        raise CatalogError(f"{label} receipt version differs from its actual inference record")
    kind = entry["kind"]
    new_kinds = {"depth-panel", "feature-panel", "matting-panel", "prompt-mask-panel", "similarity-panel", "semantic-wipe", "plate-readout", "tracking-overlay", "ocr-detection", "ocr-recognition", "speech-transcript"}
    if kind in new_kinds or payload.get("schema_version") == 2:
        _validate_inference_banner_receipt(payload, entry, label)
    if kind == "similarity-panel":
        rows, prompts = payload.get("similarities"), payload.get("prompts")
        if (not isinstance(rows, list) or not rows or not isinstance(prompts, list)
                or len(rows) != len(prompts) or {r.get("label") for r in rows} != set(prompts)):
            raise CatalogError(f"{label} needs every actual prompt similarity")
        for row in rows:
            score = row.get("score")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not -1 <= score <= 1:
                raise CatalogError(f"{label} cosine score must be in [-1,1]")
        return
    if kind in new_kinds:
        if "result.png" not in payload["files"]:
            raise CatalogError(f"{label} needs its computed result image")
        if kind == "plate-readout":
            recognition = require_mapping(payload.get("recognition"), f"{label}.recognition")
            plate = require_string(recognition.get("plate"), f"{label}.recognition.plate")
            if payload["visualization"].get("rendered_text") != plate:
                raise CatalogError(f"{label} rendered plate must match the actual CTC readout")
        if kind in {"ocr-recognition", "speech-transcript"}:
            text = require_string(require_mapping(payload.get("recognition"), label+".recognition").get("text"), label+".recognition.text")
            if payload["visualization"].get("rendered_text") != text:
                raise CatalogError(f"{label} displayed text differs from the actual model readout")
        if kind == "tracking-overlay":
            tracks = require_list(payload.get("tracks"), label+".tracks")
            ids = [t.get("id") for t in tracks]
            rendered = payload["visualization"].get("rendered_track_ids")
            if (not ids or len(set(ids)) != len(ids) or any(type(v) is not int or v <= 0 for v in ids)
                    or not isinstance(rendered, list) or not rendered or len(set(rendered)) != len(rendered)
                    or not set(rendered) <= set(ids)):
                raise CatalogError(f"{label} rendered IDs must come from its actual tracker update")
        if kind == "speech-transcript":
            audio = require_mapping(payload.get("audio"), label+".audio")
            path = validate_evidence_path(audio.get("input"), label+".audio.input", entry['commit'])
            pure = PurePosixPath(path)
            if (pure.suffix.lower() != '.wav' or not path.startswith('samples/speech/')
                    or pure.is_absolute() or '..' in pure.parts):
                raise CatalogError(f"{label} needs its pinned native speech WAV")
            result = subprocess.run(['git','show',f"{entry['commit']}:{path}"],cwd=ROOT,capture_output=True)
            if result.returncode or hashlib.sha256(result.stdout).hexdigest() != audio.get('sha256'):
                raise CatalogError(f"{label} audio bytes differ from the inference revision")
            if audio.get('sample_rate') != 16000 or type(audio.get('sample_count')) is not int or audio['sample_count'] <= 0:
                raise CatalogError(f"{label} must record the actual 16 kHz audio input")
        return
    if kind == "classification-panel":
        recorded = payload.get("topk")
        declared = entry.get("topk")
        if not isinstance(recorded, list) or len(recorded) != 5:
            raise CatalogError(f"{label} inference record needs five Top-K rows")
        if recorded != declared:
            raise CatalogError(f"{label}.topk must be the five recorded probabilities")
        for index, row in enumerate(recorded):
            if not isinstance(row, dict):
                raise CatalogError(f"{label}.topk[{index}] must be an object")
            require_string(row.get("label"), f"{label}.topk[{index}].label")
            score = row.get("score")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= float(score) <= 1:
                raise CatalogError(f"{label}.topk[{index}].score must be a probability")
        return
    if kind not in {"detection-overlay", "segmentation-overlay"}:
        raise CatalogError(f"{label}.kind is not a host-float hero")
    recorded = payload.get("detections")
    declared = entry.get("detections")
    if not isinstance(recorded, list) or not recorded:
        raise CatalogError(f"{label} inference record needs at least one detection")
    if recorded != declared:
        raise CatalogError(f"{label}.detections must be the recorded boxes")
    for index, row in enumerate(recorded):
        if not isinstance(row, dict):
            raise CatalogError(f"{label}.detections[{index}] must be an object")
        require_string(row.get("label"), f"{label}.detections[{index}].label")
        score = row.get("score")
        box = row.get("box")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= float(score) <= 1:
            raise CatalogError(f"{label}.detections[{index}].score must be a probability")
        if (
            not isinstance(box, list) or len(box) != 4
            or not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in box)
        ):
            raise CatalogError(f"{label}.detections[{index}].box must be four numbers")
    threshold = entry.get("confidence_threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 < float(threshold) <= 1:
        raise CatalogError(f"{label}.confidence_threshold must be a probability cutoff")
    if payload.get("confidence_threshold") != threshold:
        raise CatalogError(f"{label}.confidence_threshold does not match the inference record")
    for index, row in enumerate(recorded):
        if float(row["score"]) < float(threshold):
            raise CatalogError(f"{label}.detections[{index}].score is below the confidence threshold")
    if kind == "segmentation-overlay" and not payload.get("masks"):
        raise CatalogError(f"{label} segmentation record must say masks were drawn")


def _validate_board_panel(record, entry, label, revision, text_of):
    """Bind a stereo comparison to documented board output and the pinned image pair."""
    path = _hero_asset_path(entry.get("predictions_source"), label, ".json")
    receipt = require_mapping(json.loads((ROOT / path).read_text()), label)
    expected = {
        "schema_version": 2, "kind": "board-disparity-panel", "source": record["source"],
        "commit": revision, "input": entry["input"], "runtime": "display-composition",
        "documented_in": f"{record['sample_path']}/README.md", "dataset_accuracy": "not-run",
    }
    if (record["task"] != "depth" or entry.get("commit") != revision
            or entry.get("inference_receipt_version") != 2
            or any(receipt.get(key) != value for key, value in expected.items())):
        raise CatalogError(f"{label} inconsistent board panel provenance")
    documentation = text_of(receipt["documented_in"], label)
    for key in ("board", "variant", "model_file"):
        _require_in_text(require_string(receipt.get(key), label), documentation, label)
    platform = require_string(receipt.get("platform"), f"{label}.platform")
    if receipt["board"].split("-", 1)[0] != platform:
        raise CatalogError(f"{label} board does not match platform {platform}")
    if not any(item["platform"] == platform
               and item["filename"] == receipt["model_file"]
               and item["url"] == receipt.get("model_url")
               and item.get("sha256") == receipt.get("checkpoint_sha256")
               and item.get("sha256") for item in record.get("documented_downloads", [])):
        raise CatalogError(f"{label} board model must match a documented download")
    # DStereo artifacts spell the v3.1 variant as V3.1.0.
    variant = receipt["variant"]
    version = re.search(r"V(\d+\.\d+)(?:\.0)?_", receipt["model_file"])
    if not version or variant != f"v{version.group(1)}":
        raise CatalogError(f"{label} model_file does not match variant {variant}")
    expected_images = {
        "input": "left.png",
        "right_input": "right.png",
        "result": f"result_{platform}_{variant.replace('.', '_')}.png",
    }
    files = require_mapping(receipt.get("files"), label)
    images = {"banner.webp": (ROOT / entry["file"]).read_bytes()}
    for role, filename in expected_images.items():
        image = validate_evidence_path(receipt.get(role), f"{label}.{role}", revision)
        if image != f"{record['sample_path']}/test_data/{filename}":
            raise CatalogError(f"{label}.{role} expected {filename}, got {image}")
        _require_in_text(image[len(record["sample_path"]) + 1:], documentation, label)
        images[image] = subprocess.check_output(["git", "show", f"{revision}:{image}"], cwd=ROOT)
    for name, data in images.items():
        identity = require_mapping(files.get(name), label)
        if identity.get("size_bytes") != len(data) or identity.get("sha256") != hashlib.sha256(data).hexdigest():
            raise CatalogError(f"{label} board panel identity mismatch for {name}")


def _validate_hero_visual(record: dict[str, Any], relative_source: str, revision: str, text_of) -> None:
    """A pending hero is a host float render, board panel or crop/quote taken from a pinned file."""
    label = f"{relative_source}.hero_visual"
    entry = require_mapping(record.get("hero_visual"), label)
    allowed = {
        "file", "kind", "input", "predictions_source", "runtime", "quote", "labels", "scores",
        "crop", "note", "model_file", "model_url", "framework", "commit", "documented_in",
        "topk", "detections", "confidence_threshold", "inference_receipt_version",
    }
    unknown = sorted(set(entry) - allowed)
    if unknown:
        raise CatalogError(f"{label} has unknown fields: {', '.join(unknown)}")
    kind = require_string(entry.get("kind"), f"{label}.kind")
    if entry.get("runtime") == "host-float-reference":
        revision = validate_commit(entry.get("commit"), f"{label}.commit")
    image = validate_evidence_path(entry.get("input"), f"{label}.input", revision)
    suffix = PurePosixPath(image).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise CatalogError(f"{label}.input must be an image")
    found = _ls_tree(revision, image)
    if found is None or found[1] != "blob":
        raise CatalogError(f"{label}.input is not a file at {revision}: {image}")
    _hero_asset_path(entry.get("file"), f"{label}.file", ".webp")
    runtime = entry.get("runtime")
    if runtime == "host-float-reference":
        _validate_host_float_hero(entry, label, revision)
        return
    if runtime != "display-composition":
        raise CatalogError(f"{label}.runtime must be display-composition or host-float-reference")
    if kind == "depth-panel":
        _validate_board_panel(record, entry, label, revision, text_of)
        return
    if kind not in {"classification-panel", "result-crop"}:
        raise CatalogError(f"{label}.kind must be classification-panel, depth-panel or result-crop")
    source = validate_evidence_path(entry.get("predictions_source"), f"{label}.predictions_source", revision)
    if kind == "result-crop":
        if source != image:
            raise CatalogError(f"{label}.predictions_source must be the cropped result image")
        if "labels" in entry or "scores" in entry or "quote" in entry:
            raise CatalogError(f"{label} result crop must not add labels")
        crop = entry.get("crop")
        if not isinstance(crop, list) or len(crop) != 4 or not all(isinstance(item, int) and item >= 0 for item in crop):
            raise CatalogError(f"{label}.crop must be four non-negative integers")
        if crop[2] <= crop[0] or crop[3] <= crop[1]:
            raise CatalogError(f"{label}.crop must be a non-empty box")
        return
    quote = require_string(entry.get("quote"), f"{label}.quote")
    _require_in_text(quote, text_of(source, f"{label}.predictions_source"), f"{label}.quote")
    labels = entry.get("labels")
    if not isinstance(labels, list) or not labels:
        raise CatalogError(f"{label}.labels must list the quoted classes")
    cursor = 0
    for index, item in enumerate(labels):
        text = require_string(item, f"{label}.labels[{index}]")
        found_at = quote.find(text, cursor)
        if found_at < 0:
            raise CatalogError(f"{label}.labels[{index}] is not in the quote in order")
        cursor = found_at + len(text)
    scores = entry.get("scores", [])
    if scores is None:
        scores = []
    if not isinstance(scores, list):
        raise CatalogError(f"{label}.scores must be a list")
    if scores and len(scores) != len(labels):
        raise CatalogError(f"{label}.scores must align with labels")
    for index, score in enumerate(scores):
        score_text = require_string(score, f"{label}.scores[{index}]")
        if score_text not in quote:
            raise CatalogError(f"{label}.scores[{index}] is not in the quote")
        try:
            value = float(score_text)
        except ValueError as exc:
            raise CatalogError(f"{label}.scores[{index}] must be a decimal copied from the quote") from exc
        if not 0 <= value <= 1:
            raise CatalogError(f"{label}.scores[{index}] must be a ratio between 0 and 1")


def validate_pending_record(record: dict[str, Any], source_path: Path) -> dict[str, Any]:
    """Identity plus sourced facts. Released artifacts and unsourced measurements are refused."""
    relative_source = source_path.relative_to(ROOT).as_posix()
    allowed = {
        "schema_version", "registration", "id", "name", "domain", "source", "family", "task",
        "description", "sample_path", "sample_revision", "sample_kind", "supported_platforms",
        "facet_tasks", "manifest_tasks", "license", "provider",
        "upstream", "published_variants", "conversion_configs", "inputs", "usage",
        "sourced_benchmarks", "documented_downloads", "example_image", "source_input",
        "hero_visual", "variants", "model_license",
    }
    for field in PENDING_FORBIDDEN:
        if field in record:
            raise CatalogError(
                f"{relative_source}: pending records must not include {field}; "
                "remove registration: pending when the released record is complete"
            )
    unknown = sorted(set(record) - allowed)
    if unknown:
        raise CatalogError(f"{relative_source}: unknown pending fields: {', '.join(unknown)}")
    record_id = require_string(record.get("id"), f"{relative_source}.id")
    domain = require_string(record.get("domain"), f"{relative_source}.domain")
    source = require_string(record.get("source"), f"{relative_source}.source")
    family = require_string(record.get("family"), f"{relative_source}.family")
    task = require_string(record.get("task"), f"{relative_source}.task")
    require_string(record.get("name"), f"{relative_source}.name")
    if task not in TASK_REGISTRY["tasks"]:
        known = ", ".join(sorted(TASK_REGISTRY["tasks"]))
        raise CatalogError(f"{relative_source}.task must be one of {known}")
    validate_localized_text(record.get("description"), f"{relative_source}.description")
    expected_id = f"{source}/{family}/{task}"
    if record_id != expected_id:
        raise CatalogError(f"{relative_source}.id must be {expected_id}")
    expected_source = DATA_ROOT / domain / source / family / f"{task}.yaml"
    if source_path != expected_source:
        raise CatalogError(f"{relative_source}: expected path {expected_source.relative_to(ROOT)}")

    revision = validate_commit(record.get("sample_revision"), f"{relative_source}.sample_revision")
    sample_path = _safe_samples_path(record.get("sample_path"), f"{relative_source}.sample_path")
    entry_kind = lookup_sample_entry(sample_path, f"{relative_source}.sample_path", revision)
    declared_kind = record.get("sample_kind", "directory")
    if declared_kind not in {"directory", "gitlink"}:
        raise CatalogError(f"{relative_source}.sample_kind must be directory or gitlink")
    if declared_kind != entry_kind:
        raise CatalogError(
            f"{relative_source}.sample_kind is {declared_kind} but {sample_path} is a {entry_kind}"
        )

    if "license" in record:
        license_info = require_mapping(record.get("license"), f"{relative_source}.license")
        license_name = require_string(license_info.get("name"), f"{relative_source}.license.name")
        license_url = _require_https(license_info.get("url"), f"{relative_source}.license.url")
        unknown_license_keys = set(license_info) - {"name", "url", "source", "scope"}
        if unknown_license_keys:
            raise CatalogError(f"{relative_source}.license has unknown fields: {sorted(unknown_license_keys)}")
        if "scope" in license_info and license_info["scope"] not in {"sample-code", "model"}:
            raise CatalogError(f"{relative_source}.license.scope must be sample-code or model")
        if "source" in license_info:
            license_source = validate_evidence_path(license_info.get("source"), f"{relative_source}.license.source", revision)
            license_text = blob_text(
                license_source, f"{relative_source}.license.source", record["sample_revision"],
            ).lower()
            markers = LICENSE_NAME_MARKERS.get(license_name, (license_name.lower(),))
            if not any(marker in license_text for marker in markers):
                raise CatalogError(f"{relative_source}.license.name is not named in {license_source}")
            official = OFFICIAL_LICENSE_URLS.get(license_name)
            if license_url not in license_text and license_url != official:
                raise CatalogError(f"{relative_source}.license.url is neither in {license_source} nor the official page for {license_name}")
        elif license_name in OFFICIAL_LICENSE_URLS and license_url != OFFICIAL_LICENSE_URLS[license_name]:
            raise CatalogError(f"{relative_source}.license.url must be the official page when no source file is cited")
    if "provider" in record:
        require_string(record.get("provider"), f"{relative_source}.provider")
    _validate_pending_facts(record, relative_source)

    platforms = require_list(record.get("supported_platforms"), f"{relative_source}.supported_platforms")
    seen_platforms: set[str] = set()
    for index, platform_value in enumerate(platforms):
        platform_label = f"{relative_source}.supported_platforms[{index}]"
        platform_record = require_mapping(platform_value, platform_label)
        platform = require_string(platform_record.get("platform"), f"{platform_label}.platform")
        if platform not in KNOWN_PLATFORMS:
            raise CatalogError(f"{platform_label}.platform must be one of {', '.join(sorted(KNOWN_PLATFORMS))}")
        if platform in seen_platforms:
            raise CatalogError(f"{relative_source}: duplicate supported platform {platform}")
        seen_platforms.add(platform)
        validate_evidence_path(platform_record.get("evidence"), f"{platform_label}.evidence", revision)

    facet_tasks = record.get("facet_tasks", [TASK_REGISTRY["tasks"][task]["facet_id"]])
    if not isinstance(facet_tasks, list) or not facet_tasks:
        raise CatalogError(f"{relative_source}.facet_tasks must be a non-empty list")
    for index, facet_id in enumerate(facet_tasks):
        if facet_id not in TASK_FACET_IDS:
            raise CatalogError(f"{relative_source}.facet_tasks[{index}] is not a registered facet")
    manifest_tasks = record.get("manifest_tasks", [])
    if not isinstance(manifest_tasks, list) or any(not isinstance(item, str) or not item.strip() for item in manifest_tasks):
        raise CatalogError(f"{relative_source}.manifest_tasks must be a list of strings")

    normalized = copy.deepcopy(record)
    normalized["source_file"] = relative_source
    normalized["variants"] = []
    if "variants" in record:
        # Existing sourced references can coexist with independently published
        # artifacts. Their historical metrics never populate the new artifact.
        if not record.get("model_license"):
            raise CatalogError(f"{relative_source}: pending records must not include variants without an explicit model_license")
        model_license = require_mapping(record.get("model_license"), f"{relative_source}.model_license")
        if model_license.get("scope") != "model":
            raise CatalogError(f"{relative_source}.model_license.scope must be model")
        artifact_record = {**record, "license": model_license}
        artifact_record.pop("registration")
        normalized["variants"] = validate_record(artifact_record, source_path)["variants"]
    normalized["supported_platforms"].sort(key=lambda item: PLATFORM_ORDER[item["platform"]])
    return normalized


def validate_performance(performance_value: Any, platform_label: str, *, complete: bool = True) -> None:
    platform_record = {"performance": performance_value}
    performance = require_mapping(platform_record.get("performance"), f"{platform_label}.performance")
    require_string(performance.get("tool"), f"{platform_label}.performance.tool")
    require_string(performance.get("implementation"), f"{platform_label}.performance.implementation")
    require_string(performance.get("timing_scope"), f"{platform_label}.performance.timing_scope")
    thread_semantics = require_string(
        performance.get("thread_semantics"),
        f"{platform_label}.performance.thread_semantics",
    )
    if thread_semantics != "runtime_submission_concurrency":
        raise CatalogError(
            f"{platform_label}.performance.thread_semantics must be "
            "runtime_submission_concurrency"
        )
    require_nonnegative_int(performance.get("core_id"), f"{platform_label}.performance.core_id")
    require_nonnegative_int(
        performance.get("warmup_frames_per_condition"),
        f"{platform_label}.performance.warmup_frames_per_condition",
    )
    require_positive_int(
        performance.get("runs_per_condition"),
        f"{platform_label}.performance.runs_per_condition",
    )
    require_positive_int(performance.get("frames_per_run"), f"{platform_label}.performance.frames_per_run")

    stages = require_mapping(performance.get("stages"), f"{platform_label}.performance.stages")
    for stage in ("preprocess", "runtime", "postprocess", "end_to_end"):
        status = require_string(stages.get(stage), f"{platform_label}.performance.stages.{stage}")
        if status not in {"measured", "not_measured"}:
            raise CatalogError(
                f"{platform_label}.performance.stages.{stage} must be measured or not_measured"
            )
    if stages["runtime"] != "measured" and (complete or performance.get("measurements")):
        raise CatalogError(f"{platform_label}.performance.stages.runtime must be measured")

    measurements = performance.get("measurements", [])
    if complete or measurements != []:
        measurements = require_list(measurements, f"{platform_label}.performance.measurements")
    seen_threads: set[int] = set()
    for measurement_index, measurement_value in enumerate(measurements):
        measurement_label = f"{platform_label}.performance.measurements[{measurement_index}]"
        measurement = require_mapping(measurement_value, measurement_label)
        threads = require_positive_int(measurement.get("threads"), f"{measurement_label}.threads")
        if threads in seen_threads:
            raise CatalogError(f"{platform_label}.performance: duplicate thread count {threads}")
        seen_threads.add(threads)
        latency = require_number(
            measurement.get("average_latency_ms"),
            f"{measurement_label}.average_latency_ms",
        )
        minimum = require_number(
            measurement.get("observed_min_latency_ms"),
            f"{measurement_label}.observed_min_latency_ms",
        )
        maximum = require_number(
            measurement.get("observed_max_latency_ms"),
            f"{measurement_label}.observed_max_latency_ms",
        )
        fps = require_number(measurement.get("aggregate_fps"), f"{measurement_label}.aggregate_fps")
        if min(latency, minimum, maximum, fps) <= 0:
            raise CatalogError(f"{measurement_label} values must be greater than zero")
        if not minimum <= latency <= maximum:
            raise CatalogError(f"{measurement_label} latency must be within the observed range")

    end_to_end_label = f"{platform_label}.performance.end_to_end"
    end_to_end_value = performance.get("end_to_end")
    if isinstance(end_to_end_value, dict):
        end_to_end_records = [end_to_end_value]
    elif not complete and end_to_end_value in (None, []):
        end_to_end_records = []
    else:
        end_to_end_records = require_list(end_to_end_value, end_to_end_label)
    if not measurements and not end_to_end_records:
        raise CatalogError(f"{platform_label}.performance must contain an actual measured condition")
    seen_pipeline_streams: set[int] = set()
    for condition_index, condition_value in enumerate(end_to_end_records):
        condition_label = f"{end_to_end_label}[{condition_index}]"
        condition = require_mapping(condition_value, condition_label)
        pipeline_streams = validate_end_to_end_record(condition, condition_label, allow_incomplete_environment=not complete)
        if pipeline_streams in seen_pipeline_streams:
            raise CatalogError(
                f"{end_to_end_label}: duplicate pipeline_streams {pipeline_streams}"
            )
        seen_pipeline_streams.add(pipeline_streams)


def validate_converted_platform(platform: dict[str, Any], license_info: dict[str, Any], label: str, source: str = "", task: str = "") -> None:
    """Validate a downloadable artifact without claiming unmeasured board results."""
    if "license" in platform:
        license_info = require_mapping(platform["license"], f"{label}.license")
        require_string(license_info.get("name"), f"{label}.license.name")
        _require_https(license_info.get("url"), f"{label}.license.url")
        if license_info.get("scope") != "model":
            raise CatalogError(f"{label}.license.scope must be model")
    if license_info.get("scope") == "sample-code":
        raise CatalogError(f"{label}: converted artifacts require a model license")
    if "runtime_command" in platform:
        require_string(platform["runtime_command"], f"{label}.runtime_command")
    require_positive_int(platform.get("metadata_revision"), f"{label}.metadata_revision")
    artifact = platform["artifact"]
    provenance = require_mapping(platform.get("provenance"), f"{label}.provenance")
    try:
        components = validate_components(platform, platform=platform['platform'], source=source, task=task)
    except ValueError as error:
        raise CatalogError(f'{label}: {error}') from error
    identity_fields = ("source_checkpoint_sha256",) if components else ("onnx_sha256", "config_sha256", "source_checkpoint_sha256")
    for key in identity_fields:
        if not SHA256_RE.fullmatch(str(provenance.get(key, ""))):
            raise CatalogError(f"{label}.provenance.{key} must identify the actual conversion input")
    validate_commit(provenance.get("repository_commit"), f"{label}.provenance.repository_commit")
    checkpoint_revision = str(provenance.get("checkpoint_revision", ""))
    if not (COMMIT_RE.fullmatch(checkpoint_revision)
            or checkpoint_revision == "sha256:" + provenance["source_checkpoint_sha256"]):
        raise CatalogError(f"{label}.provenance.checkpoint_revision must be an immutable revision or the exact checkpoint SHA256")
    _require_https(provenance.get("source_weight_url"), f"{label}.provenance.source_weight_url")
    for key in ("toolchain_image", "toolchain_image_id", "build_id", "precision_policy"):
        require_string(provenance.get(key), f"{label}.provenance.{key}")
    conversion = require_mapping(platform.get("conversion"), f"{label}.conversion")
    outputs = require_list(conversion.get("outputs"), f"{label}.conversion.outputs")
    for index, output in enumerate(outputs):
        require_string(output.get("name"), f"{label}.conversion.outputs[{index}].name")
        require_string(output.get("dtype"), f"{label}.conversion.outputs[{index}].dtype")
        for axis, dimension in enumerate(require_list(output.get("shape"), f"{label}.conversion.outputs[{index}].shape")):
            if (source == 'clip' and artifact.get('bundle',{}).get('kind') == 'clip-image-text'
                    and output.get('name') == 'text_features' and axis == 0 and dimension == 'prompts'):
                continue
            require_positive_int(dimension, f"{label}.conversion.outputs[{index}].shape")
    validation = require_mapping(platform.get("validation"), f"{label}.validation")
    if validation.get("artifact_sha256") != artifact["sha256"]:
        raise CatalogError(f"{label}.validation must identify the same artifact SHA256")
    for key in ("conversion", "host_smoke"):
        if validation.get(key) != "passed":
            raise CatalogError(f"{label}.validation.{key} must be passed")
    board_checks = ("board_smoke", "accuracy", "runtime_1", "runtime_2", "cpp_1", "cpp_2")
    for key in board_checks:
        allowed = {"not-run", "passed", "failed"}
        if platform.get("status") == "converted" and key.startswith(("runtime_", "cpp_")):
            allowed.add("measured")
        if validation.get(key) not in allowed:
            raise CatalogError(f"{label}.validation.{key} must declare its actual execution state")
        if validation[key] in {"passed", "measured"} or (key == "accuracy" and "accuracy" in platform):
            evidence = require_mapping(validation.get("evidence", {}).get(key), f"{label}.validation.evidence.{key}")
            if evidence.get("artifact_sha256") != artifact["sha256"]:
                raise CatalogError(f"{label}.validation.evidence.{key} belongs to another artifact")
            _require_https(evidence.get("url"), f"{label}.validation.evidence.{key}.url")
    if platform.get("status") == "released" and any(validation[key] != "passed" for key in board_checks):
        raise CatalogError(f"{label}: promotion to released requires every board check to pass")
    has_accuracy = "accuracy" in platform
    if ((validation["accuracy"] == "passed" and not has_accuracy)
            or (has_accuracy and validation["accuracy"] == "not-run")):
        raise CatalogError(f"{label}: accuracy values must match a completed accuracy check")
    if has_accuracy:
        verdict = platform["accuracy"].get("acceptance", {}).get("status")
        if (validation["accuracy"] == "failed" and verdict != "fail"
                or verdict == "fail" and validation["accuracy"] != "failed"):
            raise CatalogError(f"{label}: failed accuracy must retain its measured values and fail verdict")
    performance = platform.get("performance", {})
    runtime_conditions = {item.get("threads") for item in performance.get("measurements", [])}
    cpp = performance.get("end_to_end", [])
    cpp_conditions = {item.get("pipeline_streams") for item in ([cpp] if isinstance(cpp, dict) else cpp)}
    for prefix, conditions in (("runtime", runtime_conditions), ("cpp", cpp_conditions)):
        for count in (1, 2):
            if (count in conditions) != (validation[f"{prefix}_{count}"] in {"passed", "measured"}):
                raise CatalogError(f"{label}: {prefix} {count} measurements must match their measured or passed check")
    if any(count not in {1, 2} for count in runtime_conditions | cpp_conditions):
        raise CatalogError(f"{label}: converted board conditions must be explicitly tracked as 1 or 2")


def validate_text_demo(record: dict[str, Any], variant: dict[str, Any],
                       platform: dict[str, Any], sample_path: str, label: str) -> None:
    """A compiled text demo may publish verified files while board measurements stay empty."""
    if record['domain'] != 'llm' or record['task'] != 'text-generation':
        raise CatalogError(f'{label}: demo status is reserved for text-generation samples')
    if platform.get('platform') != 's600':
        raise CatalogError(f'{label}: this text demo profile is S600 only')
    for field in ('artifact', 'accuracy', 'performance', 'reports'):
        if field not in platform or platform[field] is not None:
            raise CatalogError(f'{label}.{field} must be null for an untested demo')
    paths = {'model_manifest': f'{sample_path}/model/artifacts.json',
             'board_result': f'{sample_path}/evaluator/board_result.json'}
    documents = {}
    for field, expected in paths.items():
        if platform.get(field) != expected:
            raise CatalogError(f'{label}.{field} must be {expected}')
        try:
            documents[field] = json.loads((ROOT / expected).read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise CatalogError(f'{label}.{field}: cannot read the sample record') from error
    manifest = require_mapping(documents['model_manifest'], label + '.model_manifest')
    if (manifest.get('schema_version'), manifest.get('target'), manifest.get('scope')) != (1, 's600', 'text-generation'):
        raise CatalogError(f'{label}: invalid text artifact identity')
    source = require_mapping(manifest.get('source'), label + '.source')
    require_string(source.get('model_id'), label + '.source.model_id')
    if not COMMIT_RE.fullmatch(str(source.get('revision', ''))):
        raise CatalogError(f'{label}: source revision must be a full commit')
    if source.get('license') != record.get('license'):
        raise CatalogError(f'{label}: license must match the source model binding')
    conversion = require_mapping(manifest.get('conversion'), label + '.conversion')
    if (conversion.get('sdk'), conversion.get('status'), conversion.get('march'), conversion.get('cores')) != (
            'OELLM 2.0.0', 'passed', 'nash-p', 4):
        raise CatalogError(f'{label}: expected the compiled SDK 2.0 S600 profile')
    if (conversion.get('prefill_chunk_size'), conversion.get('context_length')) != (512, 4096):
        raise CatalogError(f'{label}: expected chunk 512 and context 4096')
    runtime = require_mapping(manifest.get('runtime'), label + '.runtime')
    if (runtime.get('type'), runtime.get('version'), runtime.get('vision_companion_required')) != ('GEMMA4', '2.0.0', True):
        raise CatalogError(f'{label}: expected the official SDK 2.0 GEMMA4 runtime')
    names, roles = set(), set()
    for asset in require_list(manifest.get('files'), label + '.files'):
        name = require_string(asset.get('name'), label + '.file.name')
        if PurePosixPath(name).name != name or name in ('.', '..') or name in names:
            raise CatalogError(f'{label}: duplicate or unsafe artifact filename')
        names.add(name)
        roles.add(asset.get('role'))
        require_positive_int(asset.get('bytes'), label + '.file.bytes')
        if not SHA256_RE.fullmatch(str(asset.get('sha256', ''))):
            raise CatalogError(f'{label}: each artifact needs its full SHA256')
    if not {'language-hbm', 'embedding', 'ple-embedding', 'runtime-vision-companion',
            'tokenizer', 'chat-template', 'source-model-card'} <= roles:
        raise CatalogError(f'{label}: incomplete language or SDK companion artifacts')
    availability = require_mapping(manifest.get('availability'), label + '.availability')
    if availability.get('package_url') is not None:
        filename = require_string(availability.get('name'), label + '.availability.name')
        if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*\.tar\.gz', filename)
                or availability.get('kind') != 'archive'):
            raise CatalogError(f'{label}: expected an Archive deployment package')
        base = f"{ARCHIVE_BASE}/rdk_s600/{record['source']}"
        if (availability['package_url'] != f'{base}/{filename}'
                or availability.get('checksums_url') != f'{base}/SHA256SUMS'):
            raise CatalogError(f'{label}: deployment package must use its Archive directory')
        require_positive_int(availability.get('size_bytes'), label + '.availability.size_bytes')
        if not SHA256_RE.fullmatch(str(availability.get('sha256', ''))):
            raise CatalogError(f'{label}: deployment package needs its full SHA256')
        verification = require_mapping(availability.get('verification'), label + '.availability.verification')
        if (verification.get('status'), verification.get('method')) != ('verified', 'anonymous-https-full-sha256'):
            raise CatalogError(f'{label}: deployment package needs full anonymous HTTPS verification')
        require_string(verification.get('checked_at'), label + '.availability.verification.checked_at')
    board = require_mapping(documents['board_result'], label + '.board_result')
    if board.get('model') != manifest.get('id') or board.get('target') != 's600':
        raise CatalogError(f'{label}: board record identity mismatch')
    if board.get('status') != 'not-run' or manifest.get('board_tests') != 'not-run':
        raise CatalogError(f'{label}: demo board status must be not-run')
    for field in ('ppl', 'ttft_ms', 'decode_tokens_per_second', 'peak_memory_bytes', 'generation_checks', 'environment'):
        if field not in board or board[field] is not None:
            raise CatalogError(f'{label}: untested board {field} must be null')
    text_input = variant.get('input')
    if text_input != {'kind': 'text', 'context_length': 4096, 'prefill_chunk_size': 512}:
        raise CatalogError(f'{label}: text input must match the compiled chunk/context profile')


def _sdk_config_files(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, str) and item and (key.endswith('_file') or key.endswith('_weight_name')):
                yield item
            else:
                yield from _sdk_config_files(item)
    elif isinstance(value, list):
        for item in value:
            yield from _sdk_config_files(item)


def validate_sdk_official(record, variant, platform, sample_path, label):
    """SDK model references retain their artifacts, conditions and empty local results."""
    profile = variant['size']
    if sample_path != 'samples/llm/oellm' or platform.get('platform') != 's600':
        raise CatalogError(f'{label}: SDK official profiles use the native S600 sample')
    index = json.loads((ROOT / sample_path / 'model/artifacts.json').read_text())
    if index.get('sdk_version') != '2.0.0' or index.get('target') != 's600' or index.get('profiles', {}).get(profile) != f'manifests/{profile}.json':
        raise CatalogError(f'{label}: unknown official SDK profile')
    for field in ('artifact', 'accuracy', 'performance', 'reports'):
        if platform.get(field) is not None or field not in platform:
            raise CatalogError(f'{label}.{field}: vendor references are separate from local results')
    expected = {'model_manifest': f'{sample_path}/model/manifests/{profile}.json',
                'board_result': f'{sample_path}/evaluator/board_results/{profile}.json',
                'official_benchmark': f'{sample_path}/evaluator/official_benchmarks.json'}
    docs = {}
    for field, name in expected.items():
        if platform.get(field) != name:
            raise CatalogError(f'{label}.{field}: incorrect SDK profile path')
        docs[field] = json.loads((ROOT / name).read_text())
    manifest = docs['model_manifest']
    task = record['task']
    if task not in {'text-gen', 'vlm', 'asr'} or record['domain'] != ('speech' if task == 'asr' else 'llm'):
        raise CatalogError(f'{label}: official SDK tasks are text, vision-language or ASR')
    if (manifest.get('schema_version'), manifest.get('id'), manifest.get('profile'), manifest.get('target'), manifest.get('scope'), manifest.get('family'), manifest.get('source_id')) != (
            1, f'oellm-{profile}-s600', profile, 's600', task, record['family'], record['source']):
        raise CatalogError(f'{label}: official SDK artifact identity mismatch')
    source = manifest['source']
    if (source.get('kind'), source.get('publisher'), source.get('sdk_version'), source.get('revision')) != ('sdk-official', 'D-Robotics', '2.0.0', None):
        raise CatalogError(f'{label}: preserve SDK provenance and unknown upstream revision')
    require_string(source.get('model_id'), label + '.model_id')
    if source.get('license') != variant.get('license', record['license']):
        raise CatalogError(f'{label}: model-variant license mismatch')
    if variant['input'] != manifest['input']:
        raise CatalogError(f'{label}: input must match the compiled SDK profile')
    conversion = manifest['conversion']
    if (conversion.get('sdk'), conversion.get('status'), conversion.get('march')) != ('OELLM 2.0.0', 'official-precompiled', 'nash-p'):
        raise CatalogError(f'{label}: expected official-precompiled nash-p artifact')
    for field in ('cores', 'prefill_chunk_size', 'context_length'):
        require_positive_int(conversion.get(field), label + '.' + field)
    runtime = manifest['runtime']
    expected_type = {'text-gen': {'LLM'}, 'vlm': {'VLM'}, 'asr': {'ASR_QWEN3', 'ASR_WHISPER'}}[task]
    entry = 'examples/asr_demo/asr_demo' if task == 'asr' else 'samples/basic/basic_sample'
    if runtime.get('type') not in expected_type or runtime.get('version') != '2.0.0' or runtime.get('entrypoint') != entry or runtime.get('config_template') != f'runtime/cpp/configs/{profile}.json':
        raise CatalogError(f'{label}: official Runtime binding mismatch')
    config_path = ROOT / sample_path / runtime['config_template']
    config_bytes = config_path.read_bytes()
    if hashlib.sha256(config_bytes).hexdigest() != runtime.get('config_source_sha256'):
        raise CatalogError(f'{label}: SDK configuration changed without its source identity')
    config = json.loads(config_bytes)
    names, roles = set(), set()
    for asset in require_list(manifest.get('files'), label + '.files'):
        name = require_string(asset.get('name'), label + '.file.name')
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or '\\' in name or name in names:
            raise CatalogError(f'{label}: unsafe or duplicate official member')
        names.add(name); roles.add(asset.get('role'))
        require_positive_int(asset.get('bytes'), label + '.file.bytes')
        if not SHA256_RE.fullmatch(str(asset.get('sha256', ''))) or asset.get('crc_verified') is not True:
            raise CatalogError(f'{label}: official members need complete hashes and ZIP CRC checks')
    required = {'language-hbm', 'embedding'} | ({'vision-hbm'} if task == 'vlm' else {'audio-hbm'} if task == 'asr' else set())
    mode = conversion.get('acceleration')
    if mode not in {'standard', 'eagle3', 'dflash'}:
        raise CatalogError(f'{label}: unknown acceleration mode')
    if mode != 'standard': required |= {'draft-hbm', 'draft-embedding'}
    if mode == 'eagle3': required.add('draft-token-map')
    if not required <= roles or not set(_sdk_config_files(config)) <= names or config['runtime_type'] != runtime['type']:
        raise CatalogError(f'{label}: incomplete official SDK model/configuration binding')
    hbms = manifest.get('hbm_metadata', [])
    if {h.get('file') for h in hbms} != {a['name'] for a in manifest['files'] if a['name'].endswith('.hbm')}:
        raise CatalogError(f'{label}: HBM metadata must cover every model graph')
    for hbm in hbms:
        if hbm.get('march') != 'nash-p' or not hbm.get('graphs'):
            raise CatalogError(f'{label}: HBM target metadata mismatch')
        require_string(hbm.get('toolkit'), label + '.compiler')
        for graph in hbm['graphs']:
            require_positive_int(graph.get('cores'), label + '.graph.cores')
    lm = next(h for h in hbms if h['file'] == config['lm_model_file'])
    if any(g['cores'] != conversion['cores'] for g in lm['graphs']) or conversion['compiler'] != lm['toolkit']:
        raise CatalogError(f'{label}: language graph/compiler identity mismatch')
    availability = manifest['availability']
    filename = availability.get('name', '')
    canonical = 'https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/llm/2.0.0/s600_models/' + filename
    if not filename.endswith('.zip') or PurePosixPath(filename).name != filename or availability.get('kind') != 'official-oss' or availability.get('package_url') != canonical:
        raise CatalogError(f'{label}: expected canonical SDK S600 OSS ZIP')
    require_positive_int(availability.get('size_bytes'), label + '.package.bytes')
    verification = availability.get('verification', {})
    if not SHA256_RE.fullmatch(str(availability.get('sha256', ''))) or (verification.get('status'), verification.get('method'), verification.get('zip_crc')) != ('verified', 'anonymous-https-full-sha256', 'passed'):
        raise CatalogError(f'{label}: publish only fully reviewed official ZIPs')
    require_string(verification.get('checked_at'), label + '.package.checked_at')
    board = docs['board_result']
    if (board.get('model'), board.get('target'), board.get('status'), manifest.get('board_tests')) != (manifest['id'], 's600', 'not-run', 'not-run'):
        raise CatalogError(f'{label}: local board status must remain not-run')
    for field in ('ppl', 'ttft_ms', 'decode_tokens_per_second', 'peak_memory_bytes', 'rtf', 'generation_checks', 'environment'):
        if field not in board or board[field] is not None:
            raise CatalogError(f'{label}: untested board {field} must be null')
    reference = docs['official_benchmark']['profiles'][profile]
    conditions, metrics = reference['source'], reference['metrics']
    kind = 'asr' if task == 'asr' else 'vlm' if task == 'vlm' else 'llm'
    if (conditions.get('publisher'), conditions.get('sdk_version'), conditions.get('hardware'), conditions.get('runtime_concurrency'), conditions.get('memory_scope'), conditions.get('mode')) != ('D-Robotics', '2.0.0', 'S600', 1, 'linux-plus-ion', mode):
        raise CatalogError(f'{label}: preserve official single-request reference conditions')
    if conditions.get('url') != f'https://developer.d-robotics.cc/oe_llm_doc/guide/benchmark/s600/{kind}_benchmark' or conditions.get('binary_sha256_binding') is not None:
        raise CatalogError(f'{label}: official reference must retain its source and unknown binary binding')
    for field in ('ttft_ms', 'memory_gb'):
        if require_number(metrics.get(field), label + '.reference.' + field) <= 0:
            raise CatalogError(f'{label}: official reference values must be positive')
    if mode == 'standard':
        if require_number(metrics.get('decode_tokens_per_second'), label + '.reference.decode') <= 0 or metrics.get('decode_tokens_per_second_range') is not None:
            raise CatalogError(f'{label}: standard decoding needs its published scalar speed')
    else:
        interval = require_list(metrics.get('decode_tokens_per_second_range'), label + '.reference.decode_range')
        if len(interval) != 2 or any(require_number(v, label + '.reference.decode_range') <= 0 for v in interval) or interval[0] > interval[1] or metrics.get('decode_tokens_per_second') is not None:
            raise CatalogError(f'{label}: speculative decoding must preserve its published range')
    if task == 'asr' and require_number(metrics.get('rtf'), label + '.reference.rtf') <= 0:
        raise CatalogError(f'{label}: ASR reference requires its published RTF')
    if metrics.get('ppl') is not None:
        raise CatalogError(f'{label}: no published PPL for these SDK references')
    cover = require_mapping(record.get('official_cover'), label + '.official_cover')
    expected_cover = f'model_zoo_web/release/assets/official-oellm/{record["family"]}.png'
    if cover.get('file') != expected_cover or cover.get('provenance') != expected_cover.removesuffix('.png') + '.json':
        raise CatalogError(f'{label}: each SDK series needs its own reviewed banner')
    provenance = json.loads((ROOT / cover['provenance']).read_text())
    if provenance.get('family') != record['family'] or provenance.get('sha256') != hashlib.sha256((ROOT / expected_cover).read_bytes()).hexdigest():
        raise CatalogError(f'{label}: SDK series banner provenance mismatch')


def validate_x5_multimodal_llm(record: dict[str, Any], variant: dict[str, Any],
                               platform: dict[str, Any], sample_path: str, label: str) -> None:
    """Validate the RDK X5 Qwen3.5-0.8B multimodal package (BPU ViT + CPU llama.cpp)."""
    profile = variant['size']
    if (record['domain'], record['task'], platform.get('platform')) != ('llm', 'vlm', 'x5'):
        raise CatalogError(f'{label}: X5 multimodal official profile requires llm/vlm on x5')
    if (record['id'], record['source'], record['family']) != ('qwen/qwen3-5-0-8b/vlm', 'qwen', 'qwen3-5-0-8b'):
        raise CatalogError(f'{label}: X5 multimodal contract is scoped to qwen/qwen3-5-0-8b/vlm')
    if profile != 'qwen3-5-0-8b-s8':
        raise CatalogError(f'{label}: unknown X5 Qwen3.5-0.8B profile')
    for field in ('artifact', 'accuracy', 'performance', 'reports'):
        if field not in platform or platform[field] is not None:
            raise CatalogError(f'{label}.{field} must be null; multimodal measurements are recorded separately')
    paths = {
        'model_manifest': f'{sample_path}/model/manifests/qwen3-5-0-8b-x5.json',
        'board_result': f'{sample_path}/evaluator/board_results/qwen3-5-0-8b-x5.json',
        'official_benchmark': f'{sample_path}/evaluator/official_benchmarks.json',
    }
    documents = {}
    for key, expected in paths.items():
        if platform.get(key) != expected:
            raise CatalogError(f'{label}.{key} must be {expected}')
        try:
            documents[key] = json.loads((ROOT / expected).read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise CatalogError(f'{label}.{key}: cannot read the X5 multimodal record') from error
    manifest = require_mapping(documents['model_manifest'], label + '.model_manifest')
    if (manifest.get('schema_version'), manifest.get('profile'), manifest.get('target'), manifest.get('scope')) != (
            1, profile, 'x5', 'vlm'):
        raise CatalogError(f'{label}: X5 multimodal artifact identity mismatch')
    if (manifest.get('id'), manifest.get('model_size')) != ('qwen3-5-0-8b-s8-x5', '0.8B'):
        raise CatalogError(f'{label}: X5 multimodal model id/size mismatch')
    require_string(manifest.get('display_name'), label + '.model_manifest.display_name')
    source = require_mapping(manifest.get('source'), label + '.source')
    if (source.get('kind'), source.get('publisher'), source.get('sdk_version')) != (
            'x5-multimodal', 'D-Robotics', 'RDK OS 3.5.0'):
        raise CatalogError(f'{label}: expected RDK X5 multimodal provenance')
    if source.get('model_id') != 'Qwen/Qwen3.5-0.8B' or source.get('revision') is not None:
        raise CatalogError(f'{label}: preserve the upstream Qwen3.5-0.8B model identity')
    if source.get('license') != record.get('license'):
        raise CatalogError(f'{label}: official model license mismatch')
    conversion = require_mapping(manifest.get('conversion'), label + '.conversion')
    if (conversion.get('status'), conversion.get('march'), conversion.get('cores')) != (
            'official-precompiled', 'bayes-e', 1):
        raise CatalogError(f'{label}: expected RDK X5 bayes-e precompiled profile')
    require_string(conversion.get('compiler'), label + '.conversion.compiler')
    require_string(conversion.get('precision_policy'), label + '.conversion.precision_policy')
    if (conversion.get('prefill_chunk_size'), conversion.get('context_length')) != (512, 4096):
        raise CatalogError(f'{label}: compiled chunk/context mismatch')
    if variant.get('input') != {'kind': 'image-text', 'context_length': 4096, 'prefill_chunk_size': 512, 'image_resolution': [448, 448]}:
        raise CatalogError(f'{label}: input must match the compiled image-text profile')
    runtime = require_mapping(manifest.get('runtime'), label + '.runtime')
    if (runtime.get('type'), runtime.get('entrypoint'), runtime.get('vision_companion_required')) != (
            'llama.cpp + X5 BPU', 'runtime/cpp/run.sh', False):
        raise CatalogError(f'{label}: expected llama.cpp + X5 BPU runtime')
    require_string(runtime.get('version'), label + '.runtime.version')
    names, roles = set(), set()
    for asset in require_list(manifest.get('files'), label + '.files'):
        name = require_string(asset.get('name'), label + '.file.name')
        if PurePosixPath(name).name != name or name in ('.', '..') or name in names:
            raise CatalogError(f'{label}: duplicate or unsafe artifact filename')
        names.add(name)
        roles.add(asset.get('role'))
        require_positive_int(asset.get('bytes'), label + '.file.bytes')
        if not SHA256_RE.fullmatch(str(asset.get('sha256', ''))) or asset.get('crc_verified') is not True:
            raise CatalogError(f'{label}: each X5 multimodal file needs its full SHA256 and CRC check')
    if not {'language-gguf', 'vision-cpu-fallback', 'vision-bpu'} <= roles:
        raise CatalogError(f'{label}: incomplete X5 multimodal model package')
    availability = require_mapping(manifest.get('availability'), label + '.availability')
    filename = 'qwen3.5-0.8b-rdk-x5.zip'
    base = f'{ARCHIVE_BASE}/rdk_x5/qwen3_5-0_8b'
    if (availability.get('kind'), availability.get('name'), availability.get('package_url'),
        availability.get('checksums_url')) != ('web-oss', filename, f'{base}/{filename}', f'{base}/SHA256SUMS'):
        raise CatalogError(f'{label}: expected the canonical Web OSS X5 ZIP package')
    require_positive_int(availability.get('size_bytes'), label + '.availability.size_bytes')
    verification = require_mapping(availability.get('verification'), label + '.availability.verification')
    if not SHA256_RE.fullmatch(str(availability.get('sha256', ''))) or (
            verification.get('status'), verification.get('method'), verification.get('zip_crc')) != (
            'verified', 'anonymous-https-full-sha256', 'passed'):
        raise CatalogError(f'{label}: X5 multimodal ZIP needs full anonymous HTTPS SHA256 and CRC verification')
    require_string(verification.get('checked_at'), label + '.availability.verification.checked_at')
    board = require_mapping(documents['board_result'], label + '.board_result')
    if (board.get('model'), board.get('target'), board.get('status'), manifest.get('board_tests')) != (
            manifest.get('id'), 'x5', 'measured', 'measured'):
        raise CatalogError(f'{label}: X5 multimodal board status must be measured')
    for field in ('ttft_ms', 'decode_tokens_per_second', 'vision_encode_ms', 'peak_memory_bytes'):
        if require_number(board.get(field), label + '.board_result.' + field) <= 0:
            raise CatalogError(f'{label}: measured board {field} must be positive')
    if board.get('generation_checks') != 'passed':
        raise CatalogError(f'{label}: measured board generation_checks must be passed')
    require_string(board.get('environment'), label + '.board_result.environment')
    benchmarks = require_mapping(documents['official_benchmark'], label + '.official_benchmark')
    reference = require_mapping(benchmarks.get('profiles', {}).get(profile), label + '.benchmark.profile')
    conditions = require_mapping(reference.get('source'), label + '.benchmark.source')
    if (conditions.get('publisher'), conditions.get('hardware'), conditions.get('runtime_concurrency'),
        conditions.get('memory_scope'), conditions.get('mode')) != (
            'D-Robotics', 'RDK X5', 1, 'linux-plus-ion', 'standard'):
        raise CatalogError(f'{label}: preserve single-request RDK X5 benchmark conditions')
    _require_https(conditions.get('url'), label + '.benchmark.source.url')
    metrics = require_mapping(reference.get('metrics'), label + '.benchmark.metrics')
    for field in ('ttft_ms', 'decode_tokens_per_second', 'vision_ms', 'memory_gb'):
        if require_number(metrics.get(field), label + '.benchmark.' + field) <= 0:
            raise CatalogError(f'{label}: benchmark {field} must be positive')
    if metrics.get('ppl') is not None:
        raise CatalogError(f'{label}: official summary metric ppl must remain null')
    cover = require_mapping(record.get('official_cover'), label + '.official_cover')
    expected_cover = f'model_zoo_web/release/assets/official-oellm/{record["family"]}.png'
    if cover.get('file') != expected_cover or cover.get('provenance') != expected_cover.removesuffix('.png') + '.json':
        raise CatalogError(f'{label}: X5 multimodal model needs its own reviewed banner')
    provenance = json.loads((ROOT / cover['provenance']).read_text(encoding='utf-8'))
    if provenance.get('family') != record['family'] or provenance.get('sha256') != hashlib.sha256((ROOT / expected_cover).read_bytes()).hexdigest():
        raise CatalogError(f'{label}: X5 multimodal banner provenance mismatch')


def validate_official_llm(record: dict[str, Any], variant: dict[str, Any],
                          platform: dict[str, Any], sample_path: str, label: str) -> None:
    """Vendor packages have published metrics, with local board results kept separate."""
    if sample_path == 'samples/llm/oellm':
        return validate_sdk_official(record, variant, platform, sample_path, label)
    if sample_path == 'samples/llm/qwen3_5-0_8b':
        return validate_x5_multimodal_llm(record, variant, platform, sample_path, label)
    profile = variant['size']
    if (record['domain'], record['task'], platform.get('platform')) != ('llm', 'text-generation', 's600'):
        raise CatalogError(f'{label}: official LLM packages are S600 text-generation profiles')
    if (record['id'], record['source'], record['family']) != ('gemma/gemma4/text-generation', 'gemma', 'gemma4'):
        raise CatalogError(f'{label}: the official OSS contract is limited to the Gemma4 sample')
    if profile not in {'e2b-w4', 'e2b-w8', 'e4b-w4', 'e4b-w8'}:
        raise CatalogError(f'{label}: unknown official Gemma profile')
    for field in ('artifact', 'accuracy', 'performance', 'reports'):
        if field not in platform or platform[field] is not None:
            raise CatalogError(f'{label}.{field} must be null; vendor benchmarks are recorded separately')
    paths = {'model_manifest': f'{sample_path}/model/manifests/{profile}.json',
             'board_result': f'{sample_path}/evaluator/board_results/{profile}.json',
             'official_benchmark': f'{sample_path}/evaluator/official_benchmarks.json'}
    documents = {}
    for key, expected in paths.items():
        if platform.get(key) != expected:
            raise CatalogError(f'{label}.{key} must be {expected}')
        try:
            documents[key] = json.loads((ROOT / expected).read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise CatalogError(f'{label}.{key}: cannot read the official model record') from error
    manifest = require_mapping(documents['model_manifest'], label + '.model_manifest')
    if (manifest.get('schema_version'), manifest.get('profile'), manifest.get('target'), manifest.get('scope')) != (
            1, profile, 's600', 'text-generation'):
        raise CatalogError(f'{label}: official artifact identity mismatch')
    scale, precision = profile.split('-')
    if (manifest.get('id'), manifest.get('model_size'), manifest.get('display_name')) != (
            f'gemma4-{profile}-official-s600-text', scale, f'Gemma4 {scale.upper()} {precision.upper()}'):
        raise CatalogError(f'{label}: official model name and profile identity mismatch')
    source = require_mapping(manifest.get('source'), label + '.source')
    if (source.get('kind'), source.get('publisher'), source.get('sdk_version')) != ('sdk-official', 'D-Robotics', '2.0.0'):
        raise CatalogError(f'{label}: expected SDK official release provenance')
    if source.get('model_id') != f'google/gemma-4-{scale.upper()}-it' or source.get('revision') is not None:
        raise CatalogError(f'{label}: preserve the vendor model identity and unknown upstream revision')
    if source.get('license') != record.get('license'):
        raise CatalogError(f'{label}: official model license mismatch')
    conversion = require_mapping(manifest.get('conversion'), label + '.conversion')
    if (conversion.get('sdk'), conversion.get('status'), conversion.get('march'), conversion.get('cores')) != (
            'OELLM 2.0.0', 'official-precompiled', 'nash-p', 4):
        raise CatalogError(f'{label}: expected the official SDK 2.0 S600 profile')
    require_string(conversion.get('compiler'), label + '.conversion.compiler')
    if (conversion.get('prefill_chunk_size'), conversion.get('context_length'), conversion.get('precision_policy')) != (512, 4096, precision):
        raise CatalogError(f'{label}: compiled precision/chunk/context mismatch')
    if variant.get('input') != {'kind': 'text', 'context_length': 4096, 'prefill_chunk_size': 512}:
        raise CatalogError(f'{label}: input must match the compiled chunk/context')
    runtime = require_mapping(manifest.get('runtime'), label + '.runtime')
    if (runtime.get('type'), runtime.get('version'), runtime.get('config_template')) != (
            'GEMMA4', '2.0.0', f'runtime/cpp/configs/{profile}.json'):
        raise CatalogError(f'{label}: expected the official SDK 2.0 GEMMA4 runtime')
    names, roles = set(), set()
    for asset in require_list(manifest.get('files'), label + '.files'):
        name = require_string(asset.get('name'), label + '.file.name')
        if PurePosixPath(name).name != name or name in ('.', '..') or name in names:
            raise CatalogError(f'{label}: duplicate or unsafe artifact filename')
        names.add(name)
        roles.add(asset.get('role'))
        require_positive_int(asset.get('bytes'), label + '.file.bytes')
        if not SHA256_RE.fullmatch(str(asset.get('sha256', ''))):
            raise CatalogError(f'{label}: each artifact needs its full SHA256')
    if not {'language-hbm', 'embedding', 'ple-embedding', 'runtime-vision-companion',
            'runtime-audio-companion', 'tokenizer', 'chat-template'} <= roles:
        raise CatalogError(f'{label}: incomplete official Gemma package')
    availability = require_mapping(manifest.get('availability'), label + '.availability')
    filename = f'Gemma4-{scale.upper()}_{precision}.zip'
    expected_url = 'https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/llm/2.0.0/s600_models/' + filename
    if (availability.get('kind'), availability.get('name'), availability.get('package_url')) != ('official-oss', filename, expected_url):
        raise CatalogError(f'{label}: expected the canonical official S600 OSS ZIP')
    require_positive_int(availability.get('size_bytes'), label + '.availability.size_bytes')
    if not SHA256_RE.fullmatch(str(availability.get('sha256', ''))):
        raise CatalogError(f'{label}: official ZIP needs its full SHA256')
    verification = require_mapping(availability.get('verification'), label + '.availability.verification')
    if (verification.get('status'), verification.get('method')) != ('verified', 'anonymous-https-full-sha256'):
        raise CatalogError(f'{label}: official ZIP needs full anonymous HTTPS verification')
    require_string(verification.get('checked_at'), label + '.availability.verification.checked_at')
    board = require_mapping(documents['board_result'], label + '.board_result')
    if (board.get('model'), board.get('target'), board.get('status'), manifest.get('board_tests')) != (
            manifest.get('id'), 's600', 'not-run', 'not-run'):
        raise CatalogError(f'{label}: local board status must remain not-run')
    for field in ('ppl', 'ttft_ms', 'decode_tokens_per_second', 'peak_memory_bytes', 'generation_checks', 'environment'):
        if field not in board or board[field] is not None:
            raise CatalogError(f'{label}: untested board {field} must be null')
    benchmarks = require_mapping(documents['official_benchmark'], label + '.official_benchmark')
    conditions = require_mapping(benchmarks.get('source'), label + '.benchmark.source')
    if (conditions.get('publisher'), conditions.get('sdk_version'), conditions.get('hardware'),
        conditions.get('runtime_concurrency'), conditions.get('prefill_chunk_size'),
        conditions.get('context_length'), conditions.get('bpu_cores'), conditions.get('memory_scope')) != (
            'D-Robotics', '2.0.0', 'S600', 1, 512, 4096, 4, 'linux-plus-ion'):
        raise CatalogError(f'{label}: official benchmark conditions must match the single-request S600 profile')
    if conditions.get('url') != 'https://developer.d-robotics.cc/oe_llm_doc/guide/benchmark/s600/gemma_benchmark.html':
        raise CatalogError(f'{label}: official benchmark must retain its S600 source')
    metrics = require_mapping(benchmarks.get('profiles', {}).get(profile), label + '.benchmark.profile')
    for field in ('ttft_ms', 'decode_tokens_per_second', 'memory_gb'):
        if require_number(metrics.get(field), label + '.benchmark.' + field) <= 0:
            raise CatalogError(f'{label}: official benchmark {field} must be positive')
    if metrics.get('ppl') is not None:
        raise CatalogError(f'{label}: the official reference has no published PPL')


def validate_record(record: dict[str, Any], source_path: Path) -> dict[str, Any]:
    relative_source = source_path.relative_to(ROOT).as_posix()
    if record.get("schema_version") != 1:
        raise CatalogError(f"{relative_source}: schema_version must be 1")
    registration = record.get("registration")
    if registration == "pending":
        return validate_pending_record(record, source_path)
    if registration is not None:
        raise CatalogError(f"{relative_source}.registration must be pending or omitted")

    record_id = require_string(record.get("id"), f"{relative_source}.id")
    domain = require_string(record.get("domain"), f"{relative_source}.domain")
    source = require_string(record.get("source"), f"{relative_source}.source")
    provider = require_string(record.get("provider"), f"{relative_source}.provider")
    family = require_string(record.get("family"), f"{relative_source}.family")
    task = require_string(record.get("task"), f"{relative_source}.task")
    validate_localized_text(record.get("description"), f"{relative_source}.description")
    license_info = require_mapping(record.get("license"), f"{relative_source}.license")
    require_string(license_info.get("name"), f"{relative_source}.license.name")
    license_url = require_string(license_info.get("url"), f"{relative_source}.license.url")
    parsed_license_url = urlparse(license_url)
    if parsed_license_url.scheme != "https" or not parsed_license_url.netloc:
        raise CatalogError(f"{relative_source}.license.url must be an absolute HTTPS URL")
    expected_id = f"{source}/{family}/{task}"
    if record_id != expected_id:
        raise CatalogError(f"{relative_source}.id must be {expected_id}")

    expected_source = DATA_ROOT / domain / source / family / f"{task}.yaml"
    if source_path != expected_source:
        raise CatalogError(f"{relative_source}: expected path {expected_source.relative_to(ROOT)}")
    revision = None
    if record.get("sample_revision") is not None:
        revision = validate_commit(record["sample_revision"], f"{relative_source}.sample_revision")
    validate_sample_path(record.get("sample_path"), f"{relative_source}.sample_path", revision)

    variants = require_list(record.get("variants"), f"{relative_source}.variants")
    seen_sizes: set[str] = set()
    for variant_index, variant_value in enumerate(variants):
        variant_label = f"{relative_source}.variants[{variant_index}]"
        variant = require_mapping(variant_value, variant_label)
        size = require_string(variant.get("size"), f"{variant_label}.size")
        if size in seen_sizes:
            raise CatalogError(f"{relative_source}: duplicate variant size {size}")
        seen_sizes.add(size)
        if "display_name" in variant:
            require_string(variant.get("display_name"), f"{variant_label}.display_name")
        if "variant_key" in variant:
            require_string(variant.get("variant_key"), f"{variant_label}.variant_key")

        input_config = require_mapping(variant.get("input"), f"{variant_label}.input")
        demo_profiles = require_list(variant.get("platforms"), f"{variant_label}.platforms")
        if any(isinstance(profile, dict) and profile.get("status") == "official" for profile in demo_profiles):
            if len(demo_profiles) != 1 or demo_profiles[0].get("status") != "official":
                raise CatalogError(f"{variant_label}: an official text model has one S600 profile")
            validate_official_llm(record, variant, demo_profiles[0], record['sample_path'], variant_label)
            continue
        if any(isinstance(profile, dict) and profile.get("status") == "demo" for profile in demo_profiles):
            if len(demo_profiles) != 1 or demo_profiles[0].get("status") != "demo":
                raise CatalogError(f"{variant_label}: a text demo has one S600 profile")
            validate_text_demo(record, variant, demo_profiles[0], record['sample_path'], variant_label)
            continue
        for dimension in ("width", "height"):
            require_positive_int(input_config.get(dimension), f"{variant_label}.input.{dimension}")

        platforms = require_list(variant.get("platforms"), f"{variant_label}.platforms")
        conversion_only = all(isinstance(item, dict) and item.get("status") == "converted" for item in platforms)
        model_info = require_mapping(variant.get("model", {}), f"{variant_label}.model")
        if not conversion_only or "parameter_count" in model_info:
            require_positive_int(model_info.get("parameter_count"), f"{variant_label}.model.parameter_count")
        if not conversion_only or "gflops" in model_info:
            if require_number(model_info.get("gflops"), f"{variant_label}.model.gflops") <= 0:
                raise CatalogError(f"{variant_label}.model.gflops must be greater than zero")

        source_input = require_mapping(input_config.get("source"), f"{variant_label}.input.source")
        require_string(source_input.get("format"), f"{variant_label}.input.source.format")
        require_string(source_input.get("dtype"), f"{variant_label}.input.source.dtype")
        require_string(source_input.get("layout"), f"{variant_label}.input.source.layout")
        source_shape = require_list(source_input.get("shape"), f"{variant_label}.input.source.shape")
        speech_features = (domain == "speech" and source_input["format"].upper() == "FEATUREMAP"
                           and source_input["layout"] == "NTC")
        speech_waveform = (domain == "speech" and source_input["format"].upper() == "FEATUREMAP"
                           and source_input["layout"] == "NT")
        video_features = (domain == "vision" and record["source"] == "3dresnet"
                          and record["task"] == "video-cls" and source_input["layout"] == "NCTHW")
        if len(source_shape) != (2 if speech_waveform else 3 if speech_features else 5 if video_features else 4):
            expected = "two NT waveform dimensions" if speech_waveform else "three NTC feature dimensions" if speech_features else "five NCTHW video dimensions" if video_features else "four dimensions"
            raise CatalogError(f"{variant_label}.input.source.shape must contain {expected}")
        for dimension_index, dimension in enumerate(source_shape):
            require_positive_int(dimension, f"{variant_label}.input.source.shape[{dimension_index}]")
        if source_shape[-2:] != [input_config["height"], input_config["width"]]:
            raise CatalogError(f"{variant_label}.input.source.shape must match input width and height")
        if require_number(source_input.get("scale"), f"{variant_label}.input.source.scale") <= 0:
            raise CatalogError(f"{variant_label}.input.source.scale must be greater than zero")

        platforms = require_list(variant.get("platforms"), f"{variant_label}.platforms")
        seen_platforms: set[str] = set()
        for platform_index, platform_value in enumerate(platforms):
            platform_label = f"{variant_label}.platforms[{platform_index}]"
            platform_record = require_mapping(platform_value, platform_label)
            platform = require_string(platform_record.get("platform"), f"{platform_label}.platform")
            if platform in seen_platforms:
                raise CatalogError(f"{variant_label}: duplicate platform {platform}")
            seen_platforms.add(platform)
            status = platform_record.get("status")
            if status not in {"released", "converted"}:
                raise CatalogError(f"{platform_label}.status must be released or converted")
            require_string(platform_record.get("converted_at" if status == "converted" else "released_at"),
                           f"{platform_label}.{'converted_at' if status == 'converted' else 'released_at'}")
            artifact = require_mapping(platform_record.get("artifact"), f"{platform_label}.artifact")
            release_base_url = validate_artifact(
                artifact,
                source=source,
                family=family,
                task=task,
                size=size,
                platform=platform,
                label=f"{platform_label}.artifact",
                build_id=(platform_record.get("provenance") or {}).get("build_id"),
                metadata_revision=platform_record.get("metadata_revision"),
            )

            reports = require_mapping(platform_record.get("reports"), f"{platform_label}.reports")
            expected_report_url = f"{release_base_url}/oe_report.html"
            if reports.get("oe_conversion_url") != expected_report_url:
                raise CatalogError(
                    f"{platform_label}.reports.oe_conversion_url must be {expected_report_url}"
                )
            expected_data_url = f"{release_base_url}/oe_report_data.json"
            if ("/assets/" in release_base_url or "oe_data_url" in reports) and reports.get("oe_data_url") != expected_data_url:
                raise CatalogError(
                    f"{platform_label}.reports.oe_data_url must be {expected_data_url}"
                )

            if status == "converted" or "validation" in platform_record and platform_record.get("metadata_revision"):
                validate_converted_platform(platform_record, license_info, platform_label, source, task)
            if status == "converted":
                if "accuracy" not in platform_record and "performance" not in platform_record:
                    continue
                if "accuracy" in platform_record:
                    validate_accuracy(platform_record["accuracy"], task, f"{platform_label}.accuracy")
                if "performance" in platform_record:
                    validate_performance(platform_record["performance"], platform_label, complete=False)
                continue

            validate_accuracy(
                platform_record.get("accuracy"),
                task,
                f"{platform_label}.accuracy",
            )
            validate_performance(platform_record.get("performance"), platform_label)

    normalized = copy.deepcopy(record)
    normalized["source_file"] = relative_source
    # Sizes outside the n/s/m/l/x ladder (for example conv-small-224) order by parameter count.
    normalized["variants"].sort(
        key=lambda item: (SIZE_ORDER.get(item["size"], 99), item.get("model", {}).get("parameter_count", float("inf")), item["size"])
    )
    for variant in normalized["variants"]:
        variant["platforms"].sort(key=lambda item: item["platform"])
    return normalized


def validate_unique_hero_inputs(records: list[dict[str, Any]]) -> None:
    """A new inference cover has one input photograph per catalog model."""
    owners: dict[str, str] = {}
    for record in records:
        hero = record.get("hero_visual", {})
        if hero.get("runtime") != "host-float-reference":
            continue
        source = _hero_asset_path(hero["predictions_source"], record["id"], ".json")
        payload = json.loads((ROOT / source).read_text())
        if payload.get("schema_version") != 2:
            continue
        digest = payload["input_sha256"]
        previous = owners.setdefault(digest, record["id"])
        if previous != record["id"]:
            raise CatalogError(f"{record['id']}: banner input photograph is already used by {previous}")


def build_catalog() -> tuple[bytes, bytes]:
    source_paths = sorted(
        path for path in DATA_ROOT.rglob("*.yaml")
        if not any(part.startswith(".") for part in path.relative_to(DATA_ROOT).parts)
    )
    if not source_paths:
        raise CatalogError(f"no YAML records found below {DATA_ROOT}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    release_count = 0
    converted_count = 0
    pending_count = 0
    demo_count = 0
    official_count = 0
    for source_path in source_paths:
        with source_path.open(encoding="utf-8") as handle:
            record = require_mapping(yaml.safe_load(handle), source_path.relative_to(ROOT).as_posix())
        normalized = validate_record(record, source_path)
        # Legacy OSS packages remain readable for historical receipt validation.
        # Every model offered by the public catalog must be served by Archive.
        for variant in normalized["variants"]:
            for platform in variant["platforms"]:
                if platform["status"] in {"demo", "official"}:
                    continue
                if not platform["artifact"]["url"].startswith(f"{ARCHIVE_BASE}/"):
                    raise CatalogError(
                        f"{normalized['id']}/{variant['size']}/{platform['platform']}: "
                        "public model downloads must use archive; verify the mirrored file before publication"
                    )
        if normalized["id"] in seen_ids:
            raise CatalogError(f"duplicate model id: {normalized['id']}")
        seen_ids.add(normalized["id"])
        if normalized.get("registration") == "pending":
            pending_count += 1
        states = [platform["status"] for variant in normalized["variants"] for platform in variant["platforms"]]
        release_count += states.count("released")
        converted_count += states.count("converted")
        demo_count += states.count("demo")
        official_count += states.count("official")
        records.append(normalized)

    validate_unique_hero_inputs(records)
    records.sort(key=lambda item: item["id"])
    catalog = {
        "schema_version": 1,
        "source": "model_zoo_web/data",
        "model_count": len(records),
        "release_count": release_count,
        "converted_count": converted_count,
        "pending_count": pending_count,
        "demo_count": demo_count,
        "official_count": official_count,
        "models": records,
    }
    catalog_bytes = (json.dumps(catalog, ensure_ascii=False, indent=2) + "\n").encode()
    catalog_sha256 = hashlib.sha256(catalog_bytes).hexdigest()
    metadata = {
        "schema_version": 1,
        "catalog": "catalog.json",
        "sha256": catalog_sha256,
        "bytes": len(catalog_bytes),
        "model_count": len(records),
        "release_count": release_count,
        "converted_count": converted_count,
        "pending_count": pending_count,
        "demo_count": demo_count,
        "official_count": official_count,
        "generator": "model_zoo_web/scripts/build_catalog.py",
    }
    metadata_bytes = (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode()
    return catalog_bytes, metadata_bytes


def write_or_check(catalog_bytes: bytes, metadata_bytes: bytes, check: bool) -> None:
    expected = ((CATALOG_PATH, catalog_bytes), (META_PATH, metadata_bytes))
    if check:
        for path, content in expected:
            if not path.is_file() or path.read_bytes() != content:
                raise CatalogError(f"generated artifact is stale: {path.relative_to(ROOT)}")
        return

    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    for path, content in expected:
        path.write_bytes(content)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify existing output without rewriting it")
    args = parser.parse_args()
    try:
        catalog_bytes, metadata_bytes = build_catalog()
        write_or_check(catalog_bytes, metadata_bytes, args.check)
    except (CatalogError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    action = "verified" if args.check else "built"
    print(f"catalog {action}: {CATALOG_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
