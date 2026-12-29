#!/usr/bin/env python3
"""Static contract checker for the unified samples layout.

The checker reads source files and documentation only.  It never downloads,
never loads a board SDK, and never executes README code blocks.  The single
exception is ``--parser-mode import`` (the default): it imports the sample's
``runtime/python/main.py`` and calls its side-effect-free ``build_parser()``
to compare documented CLI defaults against the real parser.  That import is
allowed for trusted repository code only; any import failure is recorded as
a *skipped* check with the reason, never as a pass.

Rules (IDs are decoupled from section IDs; see readme-contract §8):

  R-README-PAIR       bilingual pairing per level (README.md + README_cn.md)
  R-README-SECTIONS   fixed anchor IDs present, unique, in template order
  R-README-LINKS      relative links/images resolve to existing files and
                      intra-document fragments resolve to explicit anchors
                      (rendered prose only — fenced code blocks are not
                      scanned; their content is verbatim, not links)
  R-CLI-DEFAULTS      README parameter tables match the real parser
  R-I18N-PARAMS       en/zh parameter tables agree with each other
  R-STAGE-PURITY      stage functions (canonical preprocess/infer/postprocess
                      and the legacy pre_process/forward/post_process
                      spellings) contain no download, save/write, subprocess,
                      or destructive calls (AST)
  R-EXEMPTION         exemption bookkeeping (unknown/unused entries fail)

Rule sets (``--rule-set``):

  delivery            the delivery CI gate: bilingual pairing, anchor
                      presence/uniqueness, local links, CLI defaults and
                      en/zh table agreement.  Template section *order*
                      (R-README-SECTIONS) and architectural purity
                      (R-STAGE-PURITY) are not delivery gates: order is
                      simply not evaluated, and the purity scan is recorded
                      as an explicit skip, never a pass.
  strict              everything (default): also enforces template section
                      order and the stage purity AST scan.

Canonical default-value forms compared between the README ``Default`` column
and ``build_parser``:

  parser ``None``      -> README ``null`` or ``none`` (case-insensitive)
  parser ``True``/``False`` -> ``true`` / ``false``
  parser list/tuple    -> JSON form, e.g. ``[0]`` or ``[0, 1]``
  parser scalars       -> literal string
  absolute paths under the repository (or cwd) are compared repo-relative

Backticks and surrounding quotes in README cells are stripped first.

What this tool deliberately does NOT decide (goes to semantic review):
whether prose answers the contract's must-answer questions, whether a
``predict`` implementation duplicates stage logic, whether appended sections
are top-level or sub-sections, board behavior, and conversion correctness.

Usage:
  python3 utils/tools/sample_contract/check.py --sample samples/vision/resnet
  python3 utils/tools/sample_contract/check.py --scope maintained --report out.json
  python3 utils/tools/sample_contract/check.py --scope maintained --rule-set delivery
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Optional, Sequence
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[3]

RULE_PAIR = "R-README-PAIR"
RULE_SECTIONS = "R-README-SECTIONS"
RULE_LINKS = "R-README-LINKS"
RULE_CLI = "R-CLI-DEFAULTS"
RULE_I18N = "R-I18N-PARAMS"
RULE_PURITY = "R-STAGE-PURITY"
RULE_DIR_EVALUATOR = "R-DIR-EVALUATOR"
RULE_README_STYLE = "R-README-STYLE"
RULE_CODE_DOCSTRING = "R-CODE-DOCSTRING"
RULE_CODE_COMMENTS = "R-CODE-COMMENTS"
RULE_NO_LEGACY_ALIAS = "R-CODE-NO-LEGACY-ALIAS"
RULE_NO_GOLF = "R-CODE-NO-GOLF"
RULE_ARCH_BOUNDARY = "R-ARCH-BOUNDARY"
RULE_CPP_CONTRACT = "R-CPP-CONTRACT"
RULE_EXEMPTION = "R-EXEMPTION"
RULE_SCOPE = "R-SCOPE"

# Golden rule-set thresholds (docs/sample-standards/readme-contract.md,
# runtime-code.md §8, cpp-runtime-code.md §7).
MAX_PARAGRAPH_ZH = 220
MAX_PARAGRAPH_EN = 600
MIN_COMMENT_CHECK_LINES = 60
MAINTAINED_EVALUATOR_DOMAINS = frozenset({"vision", "llm", "speech", "robotics"})
BENCHMARK_HEADER_TOKENS = (
    "fps", "latency", "延迟", "miou", "map", "top-1", "hrt",
    "温度", "mhz", "max_abs_diff", "throughput", "吞吐",
    "ttft", "decode", "token/s", "tok/s", "ppl", "perplexity", "rtf", "memory",
)
DISALLOWED_README_PHRASES = (
    "host-verified",
    "board-verified",
    "export-verified",
    "not-run",
    "新增转换已隔离",
    "已转换，未板测",
    "板端待测",
    "待板测",
    "board validation pending",
    "差异像素均为 0",
    "不代表视频流水线吞吐",
    "不代表数据集精度",
    "本仓库没有它们的延迟记录",
    "写作意图",
    "审计过程",
    "均不受支持，下载脚本",
    "does not represent video-pipeline throughput",
    "nor dataset accuracy",
    "explicitly rejected by both the download",
    "not yet board-tested",
    "compiled_unverified",
    "status=float_checked",
    "status=config_only",
    "runtime_metadata_verified",
    "publisher_checksum_verified",
    "--runtime-source-sha256",
    "--executable-sha256",
    "has not run board",
    "have not been run",
    "no on-device build",
    "retired self-converted",
    "require no skill",
    "require neither a skill",
    "existing develop sample",
    "host abi checked",
    "host bindings checked",
    "explicitly refused",
    "explicitly rejected",
    "用户与 agent",
)
ORDERED_LIST_RE = re.compile(r"^\d+[.)]\s+")
MD_LINK_LABEL_RE = re.compile(r"!?\[([^\]]*)\]\([^)]+\)")
INLINE_CODE_RE = re.compile(r"`([^`]+)`")
SDK_HEADER_RE = re.compile(
    r'^\s*#\s*include\s*[<"](?:[^">]*/)?(hb_dnn|hb_sys|hb_ucp|hb_ucp_sys)\.h[">]'
)
CMAKE_CROSS_SAMPLE_RE = re.compile(r"(?:\.\./){2,}([a-zA-Z0-9_-]+)/runtime/")
LEGACY_STAGE_NAMES = frozenset({"pre_process", "forward", "post_process"})

# Levels: (directory, template stem, required pairing)
README_LEVELS: tuple[tuple[str, str], ...] = (
    ("", "sample"),
    ("model", "model"),
    ("runtime/python", "runtime-python"),
    ("runtime/cpp", "runtime-cpp"),
    ("conversion", "conversion"),
    ("evaluator", "evaluator"),
)

ANCHOR_RE = re.compile(r"""<a\s+id=["']([a-z0-9-]+)["']\s*/?>""")
LINK_RE = re.compile(r"""(!?)\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)""")
# Option tokens in a parameters-table option column: ``--long`` flags and
# single-dash short aliases such as ``-i``.  A short alias must stand alone —
# not preceded by a word character or another dash, not followed by one — so
# hyphenated prose (``end-to-end``), negative numbers (``-1``) and the
# interior of a ``--long`` flag never match; the long alternative is tried
# first so ``--input`` never also yields ``-i``.
OPTION_RE = re.compile(r"--[a-z0-9][a-z0-9-]*|(?<![\w-])-[A-Za-z](?![\w-])")
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")

# Fenced code blocks (CommonMark): an opening fence is 0-3 spaces of
# indentation followed by 3+ backticks or tildes (backtick fences may not
# carry a backtick in the info string); a closing fence repeats the same
# character at least as long, with nothing but spaces after it.
FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
FENCE_CLOSE_RE = re.compile(r"^ {0,3}(`+|~+)[ \t]*$")

# Stage functions whose bodies are purity-checked (runtime-code.md §9).
# The 2026-10-05 readable-runtime rollout made preprocess/infer/postprocess
# the primary stage spellings; the established pre_process/forward/
# post_process names remain covered as compatibility aliases (same body,
# thin delegation — both spellings must stay pure).
STAGE_EXACT = {
    "preprocess", "infer", "postprocess", "predict",
    "pre_process", "forward", "post_process",
}
STAGE_PREFIXES = (
    "preprocess_", "infer_", "postprocess_",
    "forward_", "pre_process_", "post_process_", "run_",
)

# Files inside runtime/python that are exempt by policy, with the recorded
# reason.  These are reported as skips, never silently ignored.
POLICY_SKIPPED_FILES = {
    "main.py": "CLI layer: saving output and argument handling live here",
    "legacy.py": "documented compatibility shim (runtime-code.md §9)",
}

# Sample-local CLI helper files.  Their *module-level* functions are the
# application boundary (argument handling, model-free listing/dry-run, model
# preparation, presentation), so stage-shaped names there — e.g. a
# ``run_prepare`` that downloads on explicit request — are recorded as
# skips, never treated as model stages.  Stage-named *methods* inside these
# files and every function in any other file stay checked; this is not a
# blanket file exemption like POLICY_SKIPPED_FILES.
CLI_HELPER_FILES = {"cli.py", "yolo_cli.py"}

DENY_CALLS: dict[str, set[str]] = {
    "download/network": {
        "urlretrieve", "urlopen", "urlretrieve", "requests.get",
        "requests.post", "requests.put", "requests.delete",
        "httpx.get", "httpx.post", "wget", "curl",
        "hf_hub_download", "snapshot_download",
        "socket.socket", "socket.create_connection",
    },
    "file write/save": {
        "cv2.imwrite", "np.save", "np.savez", "numpy.save", "numpy.savez",
        "json.dump", "yaml.dump", "open",
    },
    "subprocess": {
        "subprocess.run", "subprocess.call", "subprocess.check_call",
        "subprocess.check_output", "subprocess.Popen",
        "os.system", "os.popen", "os.execv",
    },
    "destructive fs": {
        "os.remove", "os.unlink", "os.rmdir", "shutil.rmtree",
        "shutil.move", "shutil.copy",
    },
    "dynamic execution": {"eval", "exec"},
}
DENY_SUFFIXES: tuple[tuple[str, str], ...] = (
    (".imwrite", "file write/save"),
    (".savez", "file write/save"),
    (".savefig", "file write/save"),
    (".to_csv", "file write/save"),
    (".write_bytes", "file write/save"),
    (".write_text", "file write/save"),
    (".urlretrieve", "download/network"),
)
WRITE_MODE_CHARS = set("wax+")


@dataclass
class Finding:
    """One violation with a rule ID and a repo-relative location."""

    rule: str
    path: str
    line: int
    message: str

    def as_dict(self) -> dict:
        return {"rule": self.rule, "path": self.path, "line": self.line,
                "message": self.message}


@dataclass
class Skip:
    """A check that could not run, with the reason.  Never counts as pass."""

    rule: str
    path: str
    reason: str

    def as_dict(self) -> dict:
        return {"rule": self.rule, "path": self.path, "reason": self.reason}


@dataclass
class SampleReport:
    """Findings and skips for one sample directory."""

    path: str
    findings: list[Finding] = field(default_factory=list)
    skips: list[Skip] = field(default_factory=list)
    exemptions_applied: list[dict] = field(default_factory=list)

    def add(self, rule: str, path: Path, line: int, message: str) -> None:
        self.findings.append(
            Finding(rule, display_path(path), line, message))

    def skip(self, rule: str, path: Path, reason: str) -> None:
        self.skips.append(Skip(rule, display_path(path), reason))


def display_path(path: Path) -> str:
    """Prefer repo-relative posix paths; fall back to the given form."""

    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def load_template_anchors(templates_dir: Path) -> dict[str, tuple[str, ...]]:
    """Extract the ordered required anchor IDs from the en/zh templates."""

    anchors: dict[str, tuple[str, ...]] = {}
    for stem in {stem for _, stem in README_LEVELS}:
        ids: list[str] = []
        for suffix in ("en", "zh"):
            template = templates_dir / f"{stem}.{suffix}.md"
            if not template.is_file():
                raise SystemExit(
                    f"sample-contract: missing template {template}")
            text = template.read_text(encoding="utf-8")
            file_ids = [
                match.group(1)
                for match in ANCHOR_RE.finditer(text)
                # The literal "…" anchor inside the guidance blockquote is
                # an example, not a section; the ID charset filter drops it.
            ]
            if len(set(file_ids)) != len(file_ids):
                raise SystemExit(
                    f"sample-contract: duplicate anchor id in {template}")
            if suffix == "en":
                ids = file_ids
            elif tuple(file_ids) != tuple(ids):
                raise SystemExit(
                    f"sample-contract: en/zh template anchor mismatch for "
                    f"{template.name}: {ids} vs {file_ids}")
        anchors[stem] = tuple(ids)
    return anchors


def extract_anchors(text: str) -> list[tuple[str, int]]:
    """Return [(anchor id, 1-based line)] for one markdown file."""

    results: list[tuple[str, int]] = []
    for match in ANCHOR_RE.finditer(text):
        line = text.count("\n", 0, match.start()) + 1
        results.append((match.group(1), line))
    return results


def check_sections(report: SampleReport, readme: Path,
                   required: Sequence[str],
                   check_order: bool = True) -> bool:
    """R-README-SECTIONS: presence, uniqueness, and (strict) template order.

    ``check_order=False`` (delivery rule set) keeps presence and uniqueness
    but does not require the anchors to follow the template's ordering.
    """

    text = readme.read_text(encoding="utf-8")
    anchors = extract_anchors(text)
    seen: dict[str, int] = {}
    present_ids: list[str] = []
    for anchor_id, line in anchors:
        if anchor_id in seen:
            report.add(
                RULE_SECTIONS, readme, line,
                f"duplicate anchor id {anchor_id!r} "
                f"(first at line {seen[anchor_id]})")
            continue
        seen[anchor_id] = line
        present_ids.append(anchor_id)

    for anchor_id in required:
        if anchor_id not in seen:
            report.add(
                RULE_SECTIONS, readme, 0,
                f"missing required section anchor {anchor_id!r}")

    if check_order:
        ordered = [anchor_id for anchor_id in present_ids
                   if anchor_id in required]
        expected = [anchor_id for anchor_id in required
                   if anchor_id in seen]
        if ordered != expected:
            first_line = seen.get(ordered[0], 1) if ordered else 1
            report.add(
                RULE_SECTIONS, readme, first_line,
                f"required section order deviates from template "
                f"(expected: {', '.join(expected)}; got: {', '.join(ordered)})")
    return bool(anchors)


def mask_fenced_code(text: str) -> str:
    """Blank fenced code blocks, preserving every offset and newline.

    Rendered Markdown shows fenced content verbatim, so link-shaped source
    snippets inside fences — e.g. YOLOv5's ``[i](x[i])`` indexing — are not
    hyperlinks.  Each masked character becomes a space and line breaks stay
    in place, so positions (and therefore reported line numbers) computed
    from the result match the original text exactly.  Marker character and
    length follow CommonMark: a fence closes only on the same character at
    least as long as its opening marker, with no info string after it, so
    shorter or opposite-character fences inside stay content.  An
    unterminated fence extends to the end of the text.
    """

    masked = list(text)
    open_char: Optional[str] = None
    open_length = 0
    offset = 0
    while offset < len(text):
        end = text.find("\n", offset)
        if end < 0:
            end = len(text)
        line = text[offset:end]
        if open_char is None:
            match = FENCE_OPEN_RE.match(line)
            if match is not None and (match.group(1)[0] == "~"
                                      or "`" not in match.group(2)):
                open_char = match.group(1)[0]
                open_length = len(match.group(1))
        else:
            match = FENCE_CLOSE_RE.match(line)
            if match is not None and match.group(1)[0] == open_char \
                    and len(match.group(1)) >= open_length:
                open_char = None
        if open_char is not None:
            masked[offset:end] = " " * (end - offset)
        offset = end + 1
    return "".join(masked)


def check_links(report: SampleReport, readme: Path,
                anchor_ids: set[str]) -> None:
    """R-README-LINKS: local targets and fragments must resolve.

    Only rendered prose is scanned: fenced code blocks are blanked first,
    so verbatim source like ``[i](x[i])`` is never mistaken for a link.
    """

    text = readme.read_text(encoding="utf-8")
    for match in LINK_RE.finditer(mask_fenced_code(text)):
        target = unquote(match.group(2)).strip()
        line = text.count("\n", 0, match.start()) + 1
        if SCHEME_RE.match(target) or target.startswith("//"):
            continue  # external links are outside static scope
        file_part, _, fragment = target.partition("#")
        if not file_part:
            if fragment and fragment not in anchor_ids:
                report.add(
                    RULE_LINKS, readme, line,
                    f"intra-document link #{fragment} does not match any "
                    f"explicit anchor id")
            continue
        resolved = (readme.parent / file_part)
        if not resolved.exists():
            report.add(
                RULE_LINKS, readme, line,
                f"local link target does not exist: {file_part}")


def split_table_row(line: str) -> list[str]:
    """Split one markdown table row into trimmed cells."""

    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def is_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(
        re.fullmatch(r":?-{2,}:?", cell) for cell in cells if cell) and any(
        cell for cell in cells)


DEFAULT_COLUMN_NAMES = {"default", "默认值", "默认"}


def extract_parameter_table(
    readme: Path,
) -> Optional[tuple[dict[str, str], dict[str, int], int]]:
    """Read the table following the ``parameters`` anchor.

    Returns ``(option -> canonical default, option -> line, header line)``,
    or ``None`` when the parameters section (and therefore its table) is
    absent — the section rule already covers that case.
    """

    text = readme.read_text(encoding="utf-8")
    position = text.find('<a id="parameters"></a>')
    if position < 0:
        return None
    anchor_line = text.count("\n", 0, position) + 1
    table_rows: list[tuple[int, list[str]]] = []
    in_table = False
    for offset, line in enumerate(text[position:].splitlines()):
        row_line = anchor_line + offset
        if line.strip().startswith("|"):
            in_table = True
            table_rows.append((row_line, split_table_row(line)))
            continue
        if in_table:
            break
    if len(table_rows) < 2:
        return {}, {}, 1

    header_line, header = table_rows[0]
    default_column: Optional[int] = None
    for index, cell in enumerate(header):
        if cell.lower() in DEFAULT_COLUMN_NAMES:
            default_column = index
            break
    options: dict[str, str] = {}
    option_lines: dict[str, int] = {}
    for row_line, cells in table_rows[1:]:
        if is_separator_row(cells):
            continue
        if not cells or not cells[0]:
            continue
        found = OPTION_RE.findall(cells[0])
        if not found:
            continue
        default_value = ""
        if default_column is not None and default_column < len(cells):
            default_value = cells[default_column]
        canonical = canon_readme_default(default_value)
        for option in found:
            options[option] = canonical
            option_lines[option] = row_line
    return options, option_lines, header_line


def canon_readme_default(cell: str) -> str:
    """Canonicalize a README Default cell for comparison."""

    value = cell.strip().strip("`").strip('"').strip()
    if value.lower() in {"null", "none"}:
        return "null"
    return value


def canon_parser_default(value: object) -> str:
    """Canonicalize a parser default for comparison with the README form."""

    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return json.dumps(list(value))
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("/"):
            absolute = Path(stripped)
            for base in (REPO_ROOT, Path.cwd()):
                try:
                    return absolute.relative_to(base).as_posix()
                except ValueError:
                    continue
        return stripped
    return str(value)


_IMPORT_FAILURES: dict[str, BaseException] = {}


def import_build_parser(main_py: Path) -> argparse.ArgumentParser:
    """Import ``main.py`` and call ``build_parser()``; return the parser.

    Failures propagate to the caller, which records them as skips.  A failed
    import is remembered so repeated checks (one per language) report the
    same original reason instead of secondary AttributeError noise.
    """

    key = str(main_py)
    if key in _IMPORT_FAILURES:
        raise _IMPORT_FAILURES[key]
    module_name = "_sample_contract_" + re.sub(
        r"[^a-z0-9_]", "_", key.lower())
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(module_name, main_py)
        if spec is None or spec.loader is None:  # pragma: no cover
            raise ImportError(f"cannot load spec for {main_py}")
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except BaseException as exc:
            _IMPORT_FAILURES[key] = exc
            sys.modules.pop(module_name, None)
            raise
        sys.modules[module_name] = module
    module = sys.modules[module_name]
    build = getattr(module, "build_parser", None)
    if not callable(build):
        raise AttributeError(f"{main_py} does not define build_parser()")
    return build()


def collect_parser_defaults(
    parser: argparse.ArgumentParser,
) -> dict[str, str]:
    """Flatten option strings to canonical defaults, subparsers included."""

    defaults: dict[str, str] = {}

    def walk(target: argparse.ArgumentParser) -> None:
        for action in target._actions:  # noqa: SLF001 - stable CPython API
            if isinstance(action, argparse._SubParsersAction):
                for subparser in action.choices.values():
                    walk(subparser)
                continue
            for option in action.option_strings:
                if option in {"-h", "--help"}:
                    continue
                defaults[option] = canon_parser_default(action.default)

    walk(parser)
    return defaults


def check_cli_defaults(report: SampleReport, sample_dir: Path,
                       readme: Path, parser_mode: str) -> Optional[dict]:
    """R-CLI-DEFAULTS: compare one language's table with the real parser."""

    table = extract_parameter_table(readme)
    if table is None:
        report.skip(RULE_CLI, readme,
                    "no parameters section (see R-README-SECTIONS)")
        return None
    options, option_lines, header_line = table
    if not options:
        report.add(
            RULE_CLI, readme, header_line,
            "parameters table could not be parsed (option column or rows)")
        return None

    main_py = sample_dir / "runtime" / "python" / "main.py"
    if parser_mode == "static":
        report.skip(
            RULE_CLI, readme,
            "static parser mode: build_parser not executed (no pass implied)")
        return options
    if not main_py.is_file():
        report.skip(RULE_CLI, readme,
                    f"no runtime/python/main.py to import ({main_py} absent)")
        return options
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        parser = import_build_parser(main_py)
        defaults = collect_parser_defaults(parser)
    except BaseException as exc:  # noqa: BLE001 - recorded, not raised
        report.skip(
            RULE_CLI, readme,
            f"parser import failed ({type(exc).__name__}: {exc}); "
            f"defaults not verified")
        return options

    language = "zh" if readme.name == "README_cn.md" else "en"
    for option, documented in sorted(options.items()):
        if option not in defaults:
            report.add(
                RULE_CLI, readme, option_lines.get(option, header_line),
                f"[{language}] documents option {option} absent from the "
                f"parser (default written as {documented!r})")
    for option, actual in sorted(defaults.items()):
        if option not in options:
            report.add(
                RULE_CLI, readme, header_line,
                f"[{language}] parser option {option} (default {actual!r}) "
                f"is not documented")
            continue
        if options[option] != actual:
            report.add(
                RULE_CLI, readme, option_lines.get(option, header_line),
                f"[{language}] default drift for {option}: parser "
                f"{actual!r} vs README {options[option]!r}")
    return options


def check_i18n_params(report: SampleReport, en_readme: Path,
                      zh_readme: Path, en_table: Optional[dict],
                      zh_table: Optional[dict]) -> None:
    """R-I18N-PARAMS: the two languages must document the same parameters."""

    if en_table is None or zh_table is None:
        return
    for option in sorted(set(en_table) - set(zh_table)):
        report.add(
            RULE_I18N, en_readme, 1,
            f"option {option} documented only in the English table")
    for option in sorted(set(zh_table) - set(en_table)):
        report.add(
            RULE_I18N, zh_readme, 1,
            f"option {option} documented only in the Chinese table")
    for option in sorted(set(en_table) & set(zh_table)):
        if en_table[option] != zh_table[option]:
            report.add(
                RULE_I18N, en_readme, 1,
                f"default mismatch for {option}: en {en_table[option]!r} "
                f"vs zh {zh_table[option]!r}")


def dotted_name(node: ast.AST) -> Optional[str]:
    """Reconstruct a dotted name like ``cv2.imwrite`` from an AST call."""

    parts: list[str] = []
    current: ast.AST = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
        return ".".join(reversed(parts))
    return None


def classify_call(call: ast.Call) -> Optional[tuple[str, str]]:
    """Return ``(dotted, category)`` when a call crosses a purity boundary."""

    name = dotted_name(call.func) or ""
    if not name:
        return None
    for dotted in (name, name.rsplit(".", 1)[-1]):
        for category, denied in DENY_CALLS.items():
            if dotted in denied and dotted != "open":
                return name, category
    for suffix, category in DENY_SUFFIXES:
        if name.endswith(suffix):
            return name, category
    if name == "open" or name.endswith(".open"):
        mode: Optional[str] = None
        if len(call.args) >= 2 and isinstance(call.args[1], ast.Constant) \
                and isinstance(call.args[1].value, str):
            mode = call.args[1].value
        for keyword in call.keywords:
            if keyword.arg == "mode" and isinstance(keyword.value,
                                                    ast.Constant):
                mode = keyword.value.value
        if mode is not None and any(char in mode for char in WRITE_MODE_CHARS):
            return name, "file write/save"
    return None


def check_stage_purity(report: SampleReport, sample_dir: Path) -> None:
    """R-STAGE-PURITY: AST scan of stage functions under runtime/python."""

    runtime = sample_dir / "runtime" / "python"
    if not runtime.is_dir():
        return

    def is_stage(name: str) -> bool:
        return name in STAGE_EXACT or name.startswith(STAGE_PREFIXES)

    for py_file in sorted(runtime.glob("*.py")):
        if py_file.name in POLICY_SKIPPED_FILES:
            report.skip(
                RULE_PURITY, py_file,
                f"policy skip: {POLICY_SKIPPED_FILES[py_file.name]}")
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"),
                             filename=str(py_file))
        except SyntaxError as exc:
            report.add(
                RULE_PURITY, py_file, exc.lineno or 0,
                f"cannot parse module ({exc})")
            continue
        module_level_ids = {
            id(node) for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        cli_boundary_names: list[str] = []
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not is_stage(node.name):
                continue
            if py_file.name in CLI_HELPER_FILES \
                    and id(node) in module_level_ids:
                cli_boundary_names.append(node.name)
                continue
            for child in ast.walk(node):
                if not isinstance(child, ast.Call):
                    continue
                verdict = classify_call(child)
                if verdict is None:
                    continue
                name, category = verdict
                report.add(
                    RULE_PURITY, py_file, child.lineno,
                    f"stage function {node.name}() calls {name}() — "
                    f"{category} boundary (runtime-code.md §9)")
        if cli_boundary_names:
            report.skip(
                RULE_PURITY, py_file,
                "policy skip: module-level application helpers "
                f"({', '.join(sorted(cli_boundary_names))}) are the CLI "
                "boundary, not model stages")


def _load_gitmodule_paths(repo_root: Path) -> set[Path]:
    """Return resolved submodule paths declared in .gitmodules (if present)."""

    gitmodules = repo_root / ".gitmodules"
    if not gitmodules.is_file():
        return set()
    paths: set[Path] = set()
    for line in gitmodules.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = re.match(r"^\s*path\s*=\s*(.+?)\s*$", line)
        if match:
            paths.add((repo_root / match.group(1)).resolve())
    return paths


def _is_non_sample_helper_dir(sample_dir: Path,
                              gitmodule_paths: set[Path]) -> Optional[str]:
    """Return a skip reason if ``sample_dir`` is an external gitlink or guide."""

    resolved = sample_dir.resolve()
    if resolved in gitmodule_paths:
        return "external git submodule (outside maintained sample contract)"
    has_sample_marker = any(
        (sample_dir / sub).exists()
        for sub in ("README.md", "README_cn.md", "model", "runtime",
                    "conversion", "evaluator")
    )
    if not has_sample_marker and sample_dir.name == "guides":
        return "domain documentation guides directory (not a standalone sample)"
    return None


def check_vision_evaluator_dir(report: SampleReport, sample_dir: Path) -> None:
    """R-DIR-EVALUATOR: every maintained sample must provide evaluator/ READMEs."""

    domain = sample_dir.parent.name
    if domain not in MAINTAINED_EVALUATOR_DOMAINS:
        return
    eval_dir = sample_dir / "evaluator"
    if not eval_dir.is_dir():
        report.add(
            RULE_DIR_EVALUATOR, sample_dir, 0,
            f"{domain} sample missing required evaluator/ directory "
            "(move performance/accuracy benchmarks into evaluator/README*.md)")
        return
    for name in ("README.md", "README_cn.md"):
        if not (eval_dir / name).is_file():
            report.add(
                RULE_DIR_EVALUATOR, eval_dir, 1,
                f"evaluator/{name} missing for {domain} sample")


def _strip_markdown_urls(text: str) -> str:
    """Replace markdown links and long inline code paths before measuring prose."""

    cleaned = MD_LINK_LABEL_RE.sub(r"\1", text)
    # Collapse long inline code tokens (e.g. .hbm filenames / paths) so long
    # artifact identifiers do not cause false prose-length failures.
    return INLINE_CODE_RE.sub(
        lambda m: m.group(1) if len(m.group(1)) <= 24 else m.group(1)[:12],
        cleaned,
    )


def check_readme_style(report: SampleReport, readme: Path,
                       is_root: bool) -> None:
    """R-README-STYLE: human readability, anti-AI-slop, and root table guard."""

    raw_text = readme.read_text(encoding="utf-8")
    masked = mask_fenced_code(raw_text)
    is_zh = readme.name == "README_cn.md"
    limit = MAX_PARAGRAPH_ZH if is_zh else MAX_PARAGRAPH_EN
    lines = masked.splitlines()

    # 1. Disallowed PR-audit / defensive AI phrases outside fenced code.
    for line_no, line in enumerate(lines, start=1):
        lowered = line.lower()
        for phrase in DISALLOWED_README_PHRASES:
            if phrase in lowered:
                report.add(
                    RULE_README_STYLE, readme, line_no,
                    f"disallowed PR-audit / defensive phrase {phrase!r} in "
                    "user-facing README (keep audit disclaimers in PR body)")

    # 2. Wall-of-text prose paragraph & oversized bullet guard.
    bullet_limit = limit + 40
    para_lines: list[str] = []
    para_start = 1

    def flush_paragraph() -> None:
        nonlocal para_lines
        if not para_lines:
            return
        joiner = "" if is_zh else " "
        visible = _strip_markdown_urls(joiner.join(para_lines)).strip()
        if len(visible) > limit:
            report.add(
                RULE_README_STYLE, readme, para_start,
                f"prose paragraph has {len(visible)} chars (limit {limit}); "
                "split into concise bullets or a structured table")
        para_lines = []

    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        is_bullet = (
            stripped.startswith(("- ", "* ", "+ "))
            or bool(ORDERED_LIST_RE.match(stripped))
        )
        if is_bullet:
            flush_paragraph()
            visible_bullet = _strip_markdown_urls(stripped)
            if len(visible_bullet) > bullet_limit:
                report.add(
                    RULE_README_STYLE, readme, line_no,
                    f"list item has {len(visible_bullet)} chars "
                    f"(limit {bullet_limit}); break into sub-bullets or a table")
            continue
        is_structural = (
            not stripped
            or stripped.startswith(("#", "|", "-", "*", "+", ">", "<", "!"))
        )
        if is_structural:
            flush_paragraph()
        else:
            if not para_lines:
                para_start = line_no
            para_lines.append(stripped)
    flush_paragraph()

    # 3. Root README must not dump large multi-row benchmark tables.
    if not is_root:
        return
    table_start = 0
    table_rows: list[list[str]] = []

    def flush_table() -> None:
        nonlocal table_rows
        if len(table_rows) >= 2:
            header_text = " ".join(table_rows[0]).lower()
            data_rows = [r for r in table_rows[1:] if not is_separator_row(r)]
            if len(data_rows) >= 4 and any(
                tok in header_text for tok in BENCHMARK_HEADER_TOKENS
            ):
                report.add(
                    RULE_README_STYLE, readme, table_start,
                    f"root README contains a {len(data_rows)}-row benchmark "
                    "table; move detailed latency/accuracy tables into "
                    "evaluator/README*.md and link from root README")
        table_rows = []

    for line_no, line in enumerate(lines, start=1):
        if line.strip().startswith("|"):
            if not table_rows:
                table_start = line_no
            table_rows.append(split_table_row(line))
        else:
            flush_table()
    flush_table()


def check_code_docstrings(report: SampleReport, sample_dir: Path) -> None:
    """R-CODE-DOCSTRING: Google-style docstrings on model classes & stages."""

    runtime = sample_dir / "runtime" / "python"
    if not runtime.is_dir():
        return
    skip_names = set(POLICY_SKIPPED_FILES) | CLI_HELPER_FILES | {"__init__.py"}
    stage_methods = {"preprocess", "infer", "postprocess", "predict"}

    for py_file in sorted(runtime.glob("*.py")):
        if py_file.name in skip_names:
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"),
                             filename=str(py_file))
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) or node.name.startswith("_"):
                continue
            cls_doc = ast.get_docstring(node) or ""
            if not cls_doc:
                report.add(
                    RULE_CODE_DOCSTRING, py_file, node.lineno,
                    f"public class {node.name} is missing a docstring")
            else:
                is_record = any(
                    (isinstance(dec, ast.Name) and dec.id == "dataclass")
                    or (isinstance(dec, ast.Call)
                        and isinstance(dec.func, ast.Name)
                        and dec.func.id == "dataclass")
                    or (isinstance(dec, ast.Attribute) and dec.attr == "dataclass")
                    or (isinstance(dec, ast.Call)
                        and isinstance(dec.func, ast.Attribute)
                        and dec.func.attr == "dataclass")
                    for dec in node.decorator_list
                ) or any(
                    (isinstance(base, ast.Name) and base.id == "NamedTuple")
                    or (isinstance(base, ast.Attribute) and base.attr == "NamedTuple")
                    for base in node.bases
                )
                if is_record and ("Returns:" in cls_doc or "Raises:" in cls_doc):
                    report.add(
                        RULE_CODE_DOCSTRING, py_file, node.lineno,
                        f"record class {node.name} docstring should document "
                        "Attributes instead of Returns/Raises")
            init_doc = ""
            for item in node.body:
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if item.name not in stage_methods and item.name != "__init__":
                    continue
                doc = ast.get_docstring(item) or ""
                if item.name == "__init__":
                    init_doc = doc
                if not doc:
                    report.add(
                        RULE_CODE_DOCSTRING, py_file, item.lineno,
                        f"{node.name}.{item.name}() is missing a Google-style "
                        "docstring")
                    continue
                if item.name in stage_methods:
                    params = [a.arg for a in item.args.args
                              if a.arg not in {"self", "cls"}]
                    if params and "Args:" not in doc:
                        report.add(
                            RULE_CODE_DOCSTRING, py_file, item.lineno,
                            f"{node.name}.{item.name}() docstring missing "
                            "'Args:' section (runtime-code.md §8)")
                    if "Returns:" not in doc:
                        report.add(
                            RULE_CODE_DOCSTRING, py_file, item.lineno,
                            f"{node.name}.{item.name}() docstring missing "
                            "'Returns:' section (runtime-code.md §8)")
            if cls_doc and init_doc and "Args:" in cls_doc and "Args:" in init_doc:
                report.add(
                    RULE_CODE_DOCSTRING, py_file, node.lineno,
                    f"class {node.name} docstring duplicates __init__() Args: "
                    "(keep Args/Raises on __init__ and summarize role/Attributes on class)")


def _strip_quoted_strings(line: str) -> str:
    """Replace single/double quoted string literals so comment tokens inside strings are ignored."""

    out: list[str] = []
    quote: Optional[str] = None
    escaped = False
    for ch in line:
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            out.append(" ")
        elif ch in ("'", '"'):
            quote = ch
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def _skip_leading_file_header(lines: list[str], is_python: bool) -> list[str]:
    """Skip leading shebang/SPDX/copyright header comments accurately."""

    idx = 0
    total = len(lines)
    if is_python:
        while idx < total:
            s = lines[idx].strip()
            if not s or s.startswith("#"):
                idx += 1
            else:
                break
        return lines[idx:]

    in_block = False
    while idx < total:
        s = lines[idx].strip()
        if not s:
            idx += 1
        elif in_block:
            if "*/" in s:
                in_block = False
            idx += 1
        elif s.startswith("//"):
            idx += 1
        elif s.startswith("/*"):
            if "*/" not in s[2:]:
                in_block = True
            idx += 1
        else:
            break
    return lines[idx:]


def _count_body_comments(body_lines: list[str], is_python: bool) -> tuple[int, int]:
    """Return (non_blank_body_lines, inline_comment_count) excluding Doxygen blocks."""

    non_blank = 0
    comments = 0
    in_doxygen = False
    in_c_block = False
    for raw in body_lines:
        s = raw.strip()
        if not s:
            continue
        non_blank += 1
        if is_python:
            if s.startswith("#!"):
                continue
            cleaned = _strip_quoted_strings(s)
            if "#" in cleaned:
                comments += 1
        else:
            if in_doxygen:
                if "*/" in s:
                    in_doxygen = False
                continue
            if in_c_block:
                if "*/" in s:
                    in_c_block = False
                continue
            if s.startswith("/**") or s.startswith("///"):
                if s.startswith("/**") and "*/" not in s[3:]:
                    in_doxygen = True
                continue
            cleaned = _strip_quoted_strings(s)
            if "//" in cleaned:
                comments += 1
            elif "/*" in cleaned:
                comments += 1
                if "*/" not in cleaned[cleaned.index("/*") + 2:]:
                    in_c_block = True
    return non_blank, comments


def check_code_comments(report: SampleReport, sample_dir: Path) -> None:
    """R-CODE-COMMENTS: non-trivial runtime code must include inline comments."""

    targets: list[tuple[Path, bool]] = []
    for py_dir in (sample_dir / "runtime" / "python", sample_dir / "runtime" / "cpp"):
        if py_dir.is_dir():
            for py_file in sorted(py_dir.glob("*.py")):
                if py_file.name not in {"__init__.py", "legacy.py"}:
                    targets.append((py_file, True))
    cpp_dirs = (
        sample_dir / "runtime" / "cpp" / "src",
        sample_dir / "runtime" / "cpp",
        sample_dir / "runtime" / "legacy" / "src",
    )
    seen_cpp: set[Path] = set()
    for cpp_dir in cpp_dirs:
        if not cpp_dir.is_dir():
            continue
        for ext in ("*.cpp", "*.cc"):
            for cpp_file in sorted(cpp_dir.glob(ext)):
                if cpp_file not in seen_cpp:
                    seen_cpp.add(cpp_file)
                    targets.append((cpp_file, False))

    for src_file, is_python in targets:
        lines = src_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        body = _skip_leading_file_header(lines, is_python=is_python)
        non_blank_count, comment_count = _count_body_comments(body, is_python=is_python)
        if non_blank_count < MIN_COMMENT_CHECK_LINES:
            continue
        required = max(3, non_blank_count // 80)
        if comment_count < required:
            report.add(
                RULE_CODE_COMMENTS, src_file, 1,
                f"file has {non_blank_count} non-blank body lines but only "
                f"{comment_count} inline comment(s) (minimum {required} "
                "required for human readability)")


def check_code_quality_and_arch(report: SampleReport, sample_dir: Path) -> None:
    """Golden AST/arch gates: no legacy aliases, no semicolon golf, no cross-coupling."""

    sample_domain = sample_dir.parent.name
    sample_name = sample_dir.name
    cli_names = set(POLICY_SKIPPED_FILES) | CLI_HELPER_FILES | {"__init__.py", "legacy.py"}

    for py_dir in (sample_dir / "runtime" / "python", sample_dir / "runtime" / "cpp"):
        if not py_dir.is_dir():
            continue
        is_py_runtime = py_dir.name == "python"
        for py_file in sorted(py_dir.glob("*.py")):
            if py_file.name == "__init__.py":
                continue
            text = py_file.read_text(encoding="utf-8", errors="ignore")
            try:
                tree = ast.parse(text, filename=str(py_file))
            except SyntaxError:
                continue

            # 1. R-CODE-NO-GOLF: flag semicolon-chained multi-statement lines.
            stmt_lines: dict[int, int] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.stmt) and hasattr(node, "lineno"):
                    # Only count sibling statements sharing the exact same line
                    # inside a block body.
                    body_lists = [
                        getattr(node, attr)
                        for attr in ("body", "orelse", "finalbody")
                        if isinstance(getattr(node, attr, None), list)
                    ]
                    for stmts in body_lists:
                        seen_in_block: set[int] = set()
                        for stmt in stmts:
                            ln = getattr(stmt, "lineno", 0)
                            if ln in seen_in_block:
                                stmt_lines[ln] = stmt_lines.get(ln, 1) + 1
                            else:
                                seen_in_block.add(ln)
            # Also check module-level body statements on the same line.
            top_seen: set[int] = set()
            for stmt in tree.body:
                ln = getattr(stmt, "lineno", 0)
                if ln in top_seen:
                    stmt_lines[ln] = stmt_lines.get(ln, 1) + 1
                else:
                    top_seen.add(ln)
            for ln in sorted(stmt_lines):
                report.add(
                    RULE_NO_GOLF, py_file, ln,
                    "multiple statements chained on one line with ';' "
                    "(split onto separate lines for readability, runtime-code.md §8)")

            if not is_py_runtime:
                continue

            # 2. R-CODE-NO-LEGACY-ALIAS: forbid pre_process/forward/post_process.
            if py_file.name not in cli_names:
                for node in tree.body:
                    if not isinstance(node, ast.ClassDef) or node.name.startswith("_"):
                        continue
                    for item in node.body:
                        if (isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                                and item.name in LEGACY_STAGE_NAMES):
                            report.add(
                                RULE_NO_LEGACY_ALIAS, py_file, item.lineno,
                                f"{node.name}.{item.name}() uses deprecated stage alias "
                                "(use preprocess/infer/postprocess without legacy aliases, "
                                "runtime-code.md §9)")

            # 3. R-ARCH-BOUNDARY: no model->cli inverted import, no cross-sample
            #    or runtime->conversion imports.
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if py_file.name not in cli_names and (
                        (node.level >= 1 and mod == "cli")
                        or mod.endswith(".runtime.python.cli")
                    ):
                        report.add(
                            RULE_ARCH_BOUNDARY, py_file, node.lineno,
                            "model module imports cli.py (keep dependency one-way: "
                            "main.py/cli.py -> model, runtime-code.md §3)")
                    parts = mod.split(".")
                    if len(parts) >= 3 and parts[0] == "samples":
                        if (parts[1], parts[2]) != (sample_domain, sample_name):
                            report.add(
                                RULE_ARCH_BOUNDARY, py_file, node.lineno,
                                f"cross-sample runtime import from '{mod}' "
                                "(extract shared helpers into utils/py_utils/)")
                        elif len(parts) >= 4 and parts[3] == "conversion":
                            report.add(
                                RULE_ARCH_BOUNDARY, py_file, node.lineno,
                                f"runtime imports from conversion module '{mod}' "
                                "(move runtime helpers out of conversion/)")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = alias.name.split(".")
                        if len(parts) >= 3 and parts[0] == "samples":
                            if (parts[1], parts[2]) != (sample_domain, sample_name):
                                report.add(
                                    RULE_ARCH_BOUNDARY, py_file, node.lineno,
                                    f"cross-sample runtime import '{alias.name}' "
                                    "(extract shared helpers into utils/py_utils/)")
                            elif len(parts) >= 4 and parts[3] == "conversion":
                                report.add(
                                    RULE_ARCH_BOUNDARY, py_file, node.lineno,
                                    f"runtime imports from conversion module '{alias.name}' "
                                    "(move runtime helpers out of conversion/)")

    # 4. CMake cross-sample source coupling check.
    cmake_file = sample_dir / "runtime" / "cpp" / "CMakeLists.txt"
    if cmake_file.is_file():
        for line_no, line in enumerate(
            cmake_file.read_text(encoding="utf-8", errors="ignore").splitlines(),
            start=1,
        ):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            match = CMAKE_CROSS_SAMPLE_RE.search(stripped)
            if match and match.group(1) not in {sample_name, "utils", "c_utils"}:
                report.add(
                    RULE_ARCH_BOUNDARY, cmake_file, line_no,
                    f"CMake references another sample '{match.group(1)}' directly "
                    "(extract shared C++ runtime into utils/c_utils/)")


def check_cpp_contract(report: SampleReport, sample_dir: Path) -> None:
    """R-CPP-CONTRACT: golden C++ structural boundaries (cpp-runtime-code.md)."""

    cpp_root = sample_dir / "runtime" / "cpp"
    if not cpp_root.is_dir():
        return

    # 1. Public inc/ headers must not leak vendor SDK headers.
    inc_dir = cpp_root / "inc"
    if inc_dir.is_dir():
        for ext in ("*.hpp", "*.h"):
            for header in sorted(inc_dir.glob(ext)):
                for line_no, line in enumerate(
                    header.read_text(encoding="utf-8", errors="ignore").splitlines(),
                    start=1,
                ):
                    if SDK_HEADER_RE.match(line):
                        report.add(
                            RULE_CPP_CONTRACT, header, line_no,
                            "public header under runtime/cpp/inc/ includes vendor "
                            "SDK header (keep SDK types private in src/ or utils/c_utils/, "
                            "cpp-runtime-code.md §1)")
                        break

    # 2. Model .cpp/.cc files must not log directly to std::cerr/std::cout;
    #    main.cpp/.cc must not embed benchmark clock loops.
    src_dir = cpp_root / "src"
    if src_dir.is_dir():
        for ext in ("*.cpp", "*.cc"):
            for src_file in sorted(src_dir.glob(ext)):
                lines = src_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                stem = src_file.stem
                if stem == "main":
                    for line_no, line in enumerate(lines, start=1):
                        cleaned = _strip_quoted_strings(line.split("//", 1)[0])
                        if any(tok in cleaned for tok in (
                            "steady_clock", "high_resolution_clock", "system_clock"
                        )):
                            report.add(
                                RULE_CPP_CONTRACT, src_file, line_no,
                                "main entrypoint contains benchmark timing clock "
                                "(keep main thin and move benchmarking to evaluator/ or cli, "
                                "cpp-runtime-code.md §2)")
                            break
                elif stem != "cli":
                    for line_no, line in enumerate(lines, start=1):
                        cleaned = _strip_quoted_strings(line.split("//", 1)[0])
                        if "std::cerr" in cleaned or "std::cout" in cleaned:
                            report.add(
                                RULE_CPP_CONTRACT, src_file, line_no,
                                "model implementation writes directly to std::cout/std::cerr "
                                "(keep logging in CLI boundary, cpp-runtime-code.md §3)")
                            break

    # 3. CMakeLists.txt must declare explicit RDK_TARGET gating.
    cmake_file = cpp_root / "CMakeLists.txt"
    if cmake_file.is_file():
        cmake_text = cmake_file.read_text(encoding="utf-8", errors="ignore")
        if "RDK_TARGET" not in cmake_text:
            report.add(
                RULE_CPP_CONTRACT, cmake_file, 1,
                "CMakeLists.txt missing explicit RDK_TARGET board gate "
                "(cpp-runtime-code.md §5)")


def run_sample(sample_dir: Path, templates: dict[str, tuple[str, ...]],
               parser_mode: str, rule_set: str = "strict",
               gitmodule_paths: Optional[set[Path]] = None) -> SampleReport:
    """Run every applicable rule against one sample directory."""

    report = SampleReport(path=display_path(sample_dir))
    if gitmodule_paths is None:
        gitmodule_paths = _load_gitmodule_paths(REPO_ROOT)
    skip_reason = _is_non_sample_helper_dir(sample_dir, gitmodule_paths)
    if skip_reason is not None:
        report.skip(RULE_SCOPE, sample_dir, skip_reason)
        return report

    strict = rule_set in {"strict", "golden"}
    golden = rule_set == "golden"

    if golden:
        check_vision_evaluator_dir(report, sample_dir)

    en_tables: dict[str, Optional[dict]] = {}
    zh_tables: dict[str, Optional[dict]] = {}
    runtime_en: Optional[Path] = None
    runtime_zh: Optional[Path] = None
    for directory, stem in README_LEVELS:
        level_dir = sample_dir / directory if directory else sample_dir
        if not level_dir.is_dir():
            continue
        en_readme = level_dir / "README.md"
        zh_readme = level_dir / "README_cn.md"
        for readme, label in ((en_readme, "README.md"),
                              (zh_readme, "README_cn.md")):
            if not readme.is_file():
                report.add(
                    RULE_PAIR, level_dir, 1,
                    f"{label} missing for this level "
                    f"(readme-contract §2 bilingual pairing)")
        required = templates[stem]
        for readme in (en_readme, zh_readme):
            if not readme.is_file():
                continue
            check_sections(report, readme, required, check_order=strict)
            file_anchors = {
                anchor_id
                for anchor_id, _ in extract_anchors(
                    readme.read_text(encoding="utf-8"))
            }
            check_links(report, readme, file_anchors)
            if golden:
                check_readme_style(report, readme, is_root=(stem == "sample"))
        if stem == "runtime-python":
            for readme, store in ((en_readme, en_tables),
                                  (zh_readme, zh_tables)):
                if readme.is_file():
                    store[stem] = check_cli_defaults(
                        report, sample_dir, readme, parser_mode)
            if en_readme.is_file():
                runtime_en = en_readme
            if zh_readme.is_file():
                runtime_zh = zh_readme
    if runtime_en is not None and runtime_zh is not None:
        check_i18n_params(
            report, runtime_en, runtime_zh,
            en_tables.get("runtime-python"), zh_tables.get("runtime-python"))
    if strict:
        check_stage_purity(report, sample_dir)
    elif (sample_dir / "runtime" / "python").is_dir():
        # Delivery rule set: the purity scan is deliberately not a delivery
        # gate.  Recorded as a skip so the report always names what was not
        # evaluated — never a silent pass.
        report.skip(
            RULE_PURITY, sample_dir / "runtime" / "python",
            "delivery rule set: stage purity not evaluated "
            "(opt-in via --rule-set strict)")
    if golden:
        check_code_docstrings(report, sample_dir)
        check_code_comments(report, sample_dir)
        check_code_quality_and_arch(report, sample_dir)
        check_cpp_contract(report, sample_dir)
    return report


def parse_maintained_samples(list_path: Path) -> list[tuple[str, str]]:
    """Return the ``(domain, sample)`` rows of the maintained-samples table."""

    rows: list[tuple[str, str]] = []
    for line in list_path.read_text(encoding="utf-8").splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 2 or cells[0] in {"Domain", "---", "—"}:
            continue
        if all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells if cell):
            continue
        if cells[0] and cells[1]:
            rows.append((cells[0], cells[1]))
    return rows


def resolve_maintained_scope(list_path: Path,
                             samples_root: Path) -> tuple[
        list[Path], list[Finding]]:
    """Resolve sample directories from the maintained-samples list.

    Every listed ``(domain, sample)`` row must resolve to exactly one
    ``samples/<domain>/<sample>`` directory.
    """

    findings: list[Finding] = []
    if not list_path.is_file():
        findings.append(Finding(
            RULE_SCOPE, display_path(list_path), 0,
            f"maintained-samples list not found at {list_path}"))
        return [], findings
    paths: list[Path] = []
    for domain, name in dict.fromkeys(
            parse_maintained_samples(list_path)):
        sample_dir = samples_root / domain / name
        if sample_dir.is_dir():
            paths.append(sample_dir)
        else:
            findings.append(Finding(
                RULE_SCOPE, display_path(list_path), 0,
                f"maintained row {domain}/{name!r} has no directory at "
                f"{display_path(sample_dir)}"))
    return paths, findings


@dataclass
class Exemption:
    """A reviewed exception to one finding; requires a non-empty reason.

    ``message`` optionally pins the exemption to one exact finding
    message.  Baselines over rules that report several findings at the
    same line (R-README-SECTIONS reports every missing anchor at line 0)
    must set it: without it one entry tolerates any finding of the rule
    at that path/line, so fixing one anchor and breaking another would
    keep the gate green instead of surfacing new debt.
    """

    rule: str
    path: str
    line: int
    reason: str
    message: Optional[str] = None

    @classmethod
    def from_dict(cls, raw: dict, source: Path) -> "Exemption":
        missing = [key for key in ("rule", "path", "line", "reason")
                   if key not in raw]
        if missing or not str(raw.get("reason", "")).strip():
            raise SystemExit(
                f"sample-contract: malformed exemption in {source}: {raw}")
        return cls(str(raw["rule"]), str(raw["path"]), int(raw["line"]),
                   str(raw["reason"]),
                   str(raw["message"]) if "message" in raw else None)


def load_exemptions(path: Optional[Path]) -> list[Exemption]:
    if path is None:
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw.get("exemptions", raw) if isinstance(raw, dict) else raw
    return [Exemption.from_dict(entry, path) for entry in entries]


def apply_exemptions(report: SampleReport,
                     exemptions: list[Exemption],
                     matched_indexes: Optional[set] = None) -> list[Finding]:
    """Drop exempted findings and record them; return unmatched leftovers.

    ``matched_indexes`` carries exemption indexes already consumed by
    earlier reports of the same run.  Without it, an exemption matched in
    one sample's report would resurface as "unused" against every other
    report and turn into phantom violations in multi-sample runs.
    """

    if matched_indexes is None:
        matched_indexes = set()
    remaining: list[Finding] = []
    for finding in report.findings:
        for index, exemption in enumerate(exemptions):
            if index in matched_indexes:
                continue
            if (exemption.rule == finding.rule
                    and exemption.path == finding.path
                    and exemption.line == finding.line
                    and (exemption.message is None
                         or exemption.message == finding.message)):
                matched_indexes.add(index)
                report.exemptions_applied.append({
                    "rule": finding.rule, "path": finding.path,
                    "line": finding.line, "reason": exemption.reason,
                })
                break
        else:
            remaining.append(finding)
    report.findings = remaining
    return [exemptions[i] for i in range(len(exemptions))
            if i not in matched_indexes]


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the checker's own CLI parser (side-effect free)."""

    parser = argparse.ArgumentParser(
        prog="sample-contract",
        description="Static README/interface contract checker for unified "
                    "samples.")
    parser.add_argument(
        "--sample", action="append", default=[], metavar="PATH",
        help="sample directory to check (repeatable)")
    parser.add_argument(
        "--scope", metavar="SCOPE",
        help="check 'maintained' samples from sample-scope.md or 'all' "
             "directories under --samples-root (skipping git submodules and "
             "guides/)")
    parser.add_argument(
        "--scope-list", type=Path,
        default=REPO_ROOT / "utils/tools/sample_contract/sample-scope.md",
        help="maintained-samples markdown used by --scope")
    parser.add_argument(
        "--rule-set", choices=("delivery", "strict", "golden"), default="strict",
        help="delivery: bilingual pairing, anchor presence/uniqueness, local "
             "links, CLI defaults and en/zh table agreement (section order "
             "and stage purity recorded as skips); strict: adds template "
             "section order and stage purity (default); golden: adds vision "
             "evaluator/ requirement, README human-readability/anti-AI-slop "
             "lint, Google-style docstrings and inline code comments")
    parser.add_argument(
        "--samples-root", type=Path, default=REPO_ROOT / "samples",
        help="root directory holding <domain>/<sample> directories")
    parser.add_argument(
        "--templates-dir", type=Path,
        default=REPO_ROOT / "docs/sample-standards/templates",
        help="directory holding the bilingual README templates")
    parser.add_argument(
        "--parser-mode", choices=("import", "static"), default="import",
        help="import mode calls the trusted sample's build_parser(); "
             "static mode never executes sample code and records skips")
    parser.add_argument(
        "--exemptions", type=Path, metavar="JSON",
        help="JSON file of reviewed exceptions "
             "(rule, path, line, reason; reason is mandatory)")
    parser.add_argument(
        "--format", choices=("text", "json"), default="text",
        help="output format on stdout")
    parser.add_argument(
        "--report", type=Path, metavar="PATH",
        help="write the full JSON report to this file (evidence record)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point; returns 0 when no violations, 1 when violations exist."""

    args = build_arg_parser().parse_args(argv)
    if args.scope not in (None, "maintained", "all"):
        print(f"sample-contract: invalid --scope value: {args.scope!r} "
              "(expected 'maintained' or 'all')", file=sys.stderr)
        return 2
    if not args.sample and not args.scope:
        print("sample-contract: pass --sample PATH or --scope maintained|all",
              file=sys.stderr)
        return 2

    try:
        templates = load_template_anchors(args.templates_dir)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 2

    gitmodule_paths = _load_gitmodule_paths(REPO_ROOT)
    sample_dirs = [Path(target) for target in args.sample]
    scope_findings: list[Finding] = []
    if args.scope == "maintained":
        resolved, scope_findings = resolve_maintained_scope(
            args.scope_list, args.samples_root)
        sample_dirs.extend(resolved)
    elif args.scope == "all":
        if args.samples_root.is_dir():
            for domain_dir in sorted(args.samples_root.iterdir()):
                if not domain_dir.is_dir() or domain_dir.name.startswith((".", "_")):
                    continue
                for candidate in sorted(domain_dir.iterdir()):
                    if not candidate.is_dir() or candidate.name.startswith((".", "_")):
                        continue
                    sample_dirs.append(candidate)

    try:
        exemptions = load_exemptions(args.exemptions)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 2

    reports: list[SampleReport] = []
    for sample_dir in dict.fromkeys(sample_dirs):
        if not sample_dir.is_dir():
            print(f"sample-contract: no such sample directory: "
                  f"{sample_dir}", file=sys.stderr)
            return 2
        reports.append(
            run_sample(sample_dir, templates, args.parser_mode,
                       rule_set=args.rule_set,
                       gitmodule_paths=gitmodule_paths))
    if not reports:
        # Scope resolution produced nothing; findings still need a home.
        reports.append(SampleReport(path=display_path(args.samples_root)))

    matched_indexes: set = set()
    for report in reports:
        apply_exemptions(report, exemptions, matched_indexes)
    # An exemption counts as unused only if no report in this run matched
    # it — per-report leftovers would flag yolo's baseline entries against
    # every other sample in scope runs.
    unused = [exemptions[i] for i in range(len(exemptions))
              if i not in matched_indexes]
    for exemption in unused:
        reports[0].findings.append(Finding(
            RULE_EXEMPTION, exemption.path, exemption.line,
            f"unused exemption ({exemption.reason[:60]})"))
    for finding in scope_findings:
        reports[0].findings.append(finding)

    payload = {
        "tool": "sample-contract",
        "parser_mode": args.parser_mode,
        "rule_set": args.rule_set,
        "templates_dir": display_path(args.templates_dir),
        "samples": [
            {
                "path": report.path,
                "findings": [f.as_dict() for f in report.findings],
                "skips": [s.as_dict() for s in report.skips],
                "exemptions_applied": report.exemptions_applied,
            }
            for report in reports
        ],
        "summary": {
            "samples": len(reports),
            "violations": sum(len(r.findings) for r in reports),
            "skips": sum(len(r.skips) for r in reports),
            "exemptions_applied": sum(len(r.exemptions_applied)
                                      for r in reports),
        },
    }

    if args.format == "json":
        json.dump(payload, sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
    else:
        for report in reports:
            print(f"sample: {report.path}")
            for finding in report.findings:
                location = (f"{finding.path}:{finding.line}"
                            if finding.line else finding.path)
                print(f"  {finding.rule} {location} {finding.message}")
            for skip in report.skips:
                print(f"  skipped {skip.rule} {skip.path}: {skip.reason}")
            for applied in report.exemptions_applied:
                print(f"  exempted {applied['rule']} {applied['path']}:"
                      f"{applied['line']} — {applied['reason']}")
        summary = payload["summary"]
        print(f"summary: {summary['samples']} samples, "
              f"{summary['violations']} violations, "
              f"{summary['skips']} skips, "
              f"{summary['exemptions_applied']} exemptions applied")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")

    return 1 if payload["summary"]["violations"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
