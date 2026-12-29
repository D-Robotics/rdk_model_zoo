English | [简体中文](README_cn.md)

<!-- Keep section anchors, fill ⟪…⟫ and remove guidance before publishing. Maintain the Chinese version alongside this file.
Editorial style: concise, bullet-first, developer-facing; keep paragraphs short (<= 3 sentences); keep full multi-board benchmark tables in evaluator/README.md; never include PR audit tags or defensive AI disclaimers. Golden reference: samples/vision/dstereo/README.md. -->

# ⟪Model Name⟫ (⟪task⟫)

<a id="overview"></a>
## Overview

> **Must answer:** task background and typical use cases (what real problem it solves); core algorithm principle and model/variant highlights; official paper/repo links; where it sits in this repository. Keep paragraphs short (<= 3 sentences) with concise bullets, without over-compressing into a bare one-line I/O spec.

⟪Paragraph 1 (1–2 sentences): intuitively explain the task background and real-world use cases (e.g., detection, tracking, stereo depth, cross-camera retrieval).⟫

⟪Paragraph 2 (1–2 sentences): summarize the core algorithm mechanism and edge-deployment strengths, linking the official paper/upstream repository.⟫

- **Core capability**: ⟪task output and typical usage⟫
- **Model highlights / variants**: ⟪e.g., scale tiers or weight trade-offs⟫
- **Boards & runtimes**: ⟪supported RDK boards and Python / C++ runtimes⟫
- **Official source**: ⟪paper/upstream repository links⟫

⟪Put detailed board×variant artifacts in the support matrix; put tensor I/O and APIs in the runtime guide. Do not explain editorial choices in the finished README.⟫

<a id="directory"></a>
## Directory structure

⟪List the actual files and their roles.⟫

<a id="support-matrix"></a>
## Support Matrix

> **Must answer:** available targets × variants × languages, their artifacts
> and any required SDK or model configuration.

| Target | Variant | Language | Artifact and environment |
| --- | --- | --- | --- |
| ⟪x5 / s100 / s100p / s600⟫ | ⟪variant⟫ | ⟪Python / C++⟫ | ⟪actual artifact and SDK⟫ |

⟪State the required model artifact or SDK for any conditional combination.⟫

<a id="prerequisites"></a>
## Prerequisites

> **Must answer:** board + system image version; toolchain requirements; Python
> dependencies; disk/memory constraints. Concrete version numbers only (“latest”
> is not a version).

- Board: ⟪e.g. RDK X5 (8GB/4GB), system image ≥ ⟪version⟫⟫
- Python: ⟪version⟫ with ⟪deps or “board image built-ins only”⟫
- Model artifact prepared in advance (see [Quick Start](#quickstart)).

<a id="quickstart"></a>
## Quick Start

> **Must answer:** ONE complete path from model preparation to a visible result.
> Every command states its cwd, where prerequisite files come from, parameters,
> output, and expected output. Prepare models explicitly using the actual
> script and target-selection arguments.

```bash
# cwd: repository root
⟪actual model-preparation command with its supported arguments⟫
# expect: artifact at ⟪path⟫; state the downloader's checksum result or local SHA-256

# cwd: repository root
python3 samples/⟪domain⟫/⟪name⟫/runtime/python/main.py ⟪actual target-selection arguments⟫ ⟪input⟫
# expect: ⟪observable output, e.g. Top-5 list printed / result file path⟫
```

⟪If a run.sh convenience script exists, mention it AFTER the explicit path.⟫

<a id="expected-results"></a>
## Expected Results

> **Must answer:** what a single-image run produces — output file paths,
> visualization image, and concrete output summary. **Do NOT** dump full
> multi-board accuracy/latency tables here; link to `evaluator/README.md`.

⟪e.g. visual result on test_data/⟪image⟫ and output file list; see [evaluator/README.md](evaluator/README.md#reference-results) for full board benchmarks.⟫

<a id="entry-points"></a>
## Entry Points

> **Must answer:** links + one-line description for each entry; absent entries
> state the reason instead of a link.

- Model preparation: [`model/README.md`](model/README.md) — ⟹ ⟪one line⟫
- Python runtime: [`runtime/python/README.md`](runtime/python/README.md) — ⟹ ⟪one line⟫
- ⟪C++ runtime: [`runtime/cpp/README.md`](runtime/cpp/README.md) — ⟹ ⟪one line⟫⟫
- Conversion: [`conversion/README.md`](conversion/README.md) — ⟹ ⟪one line or absence reason⟫
- Evaluation: [`evaluator/README.md`](evaluator/README.md) — ⟹ ⟪one line or absence reason⟫

<a id="license"></a>
## License

> **Must answer:** license of the model weights and of the sample code; relation
> to the repository top-level LICENSE.

⟪e.g. Code: repository LICENSE; weights: ⟪license⟫ (source: ⟪link⟫).⟫
