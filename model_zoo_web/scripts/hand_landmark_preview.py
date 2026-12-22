"""Prepare native Model Zoo entries from verified board receipts and landmark predictions."""

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

CATALOG_ID = "hand_landmark/mediapipe_hands/hand-landmark"
BASE = "https://model-zoo-web.oss-cn-beijing.aliyuncs.com/"


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {path.name}")
    return data


def cover(photo, hands):
    """Two crops from one board prediction. Coordinates stay in source pixels."""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1672 941" width="1672" height="941">'
    ]
    chains = [
        (0, 1, 2, 3, 4),
        (0, 5, 6, 7, 8),
        (5, 9, 10, 11, 12),
        (9, 13, 14, 15, 16),
        (13, 17, 18, 19, 20),
        (0, 17),
    ]
    for index, hand in enumerate(hands):
        left = hand["label"] == "Left"
        color = "#46ffdc" if left else "#ffce45"
        points = hand["landmarks"]
        box = "0 536 268 302" if left else "261 242 248 279"
        svg.append(
            f'<svg x="{836*index}" width="836" height="941" viewBox="{box}" preserveAspectRatio="xMidYMid slice" overflow="hidden">'
        )
        svg.append(
            f'<image width="640" height="960" href="data:image/jpeg;base64,{photo}"/>'
        )
        for chain in chains:
            coords = " ".join(f"{points[i][0]:.2f},{points[i][1]:.2f}" for i in chain)
            svg.append(
                f'<polyline stroke="{color}" stroke-width="2" fill="none" points="{coords}"/>'
            )
        for x, y, _ in points:
            svg.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}" stroke="#13263f"/>'
            )
        svg.append("</svg>")
    return "".join(svg) + "</svg>"


def benchmark(graph, receipt):
    """The first two tiles describe one graph. End-to-end and accuracy cover the pair."""
    runtime = [
        dict(metric=metric, concurrency=run["threads"], value=run[field], unit=unit)
        for run in graph["runs"]
        for metric, field, unit in (
            ("latency", "latency_ms", "ms"),
            ("throughput", "fps", "FPS"),
        )
    ]
    pipeline = [
        dict(
            timing=dict(pipelineStreams=r["streams"]),
            throughputFps=r["fps"],
            metrics={
                name: dict(value=r[key]["mean"])
                for name, key in (
                    ("endToEnd", "total"),
                    ("preprocess", "pre"),
                    ("runtime", "infer"),
                    ("postprocess", "post"),
                )
            },
        )
        for r in receipt["cpp"]
    ]
    accuracy = [
        dict(
            metric=label,
            unit=unit,
            model_stage=stage,
            value=receipt["metrics"][source]["metrics"][key],
        )
        for key, label, unit in (
            ("PCK@0.2", "PCK@0.2 (%)", "ratio"),
            ("AUC", "AUC 0–0.2 (%)", "ratio"),
            ("EPE_px", "EPE (px)", "px"),
        )
        for source, stage in (("onnx", "float"), (receipt["platform"], "quantized"))
    ]
    return dict(
        performance=runtime, endToEnd=pipeline, accuracy=accuracy, documentation=True
    )


def variant(entry, receipt, stage, board_url):
    target = receipt["platform"]
    graph = receipt["graphs"][stage]
    size = 192 if stage == "palm" else 224
    ext = "bin" if target == "x5" else "hbm"
    sample = "samples/vision/hand_landmark"
    model = dict(entry)
    model.update(
        id=entry["id"] + "-" + stage,
        variantName=f"{stage.title()} {size}",
        modelSize=stage,
        samplePath=sample,
        sample=f"{CATALOG_ID}/{stage}",
        shape=f"{size} × {size} · NV12",
        source=entry["upstream"][0]["url"],
        documents=dict(
            runtime="docs/hand_landmark/runtime_cn.md",
            conversion="docs/hand_landmark/conversion_cn.md",
        ),
        documentsEn=dict(
            runtime="docs/hand_landmark/runtime.md",
            conversion="docs/hand_landmark/conversion.md",
        ),
        description="先检测手掌，再为每只手预测 21 个关键点及左右手类别。请下载同一平台的两个模型。推理耗时与吞吐量对应所选模型，端到端耗时为双手整条流程。精度仅来自 3 张回归图。",
        descriptionEn="Detect palms, then estimate 21 landmarks and handedness per hand. Download both stages for the same board. Inference and throughput refer to the selected stage. End-to-end covers two hands. Accuracy is limited to three regression images.",
        coverImage="assets/models/hand-x5.svg",
        coverLabel="C++ · X5",
        assets=[
            dict(
                filename=graph["name"],
                url=graph["url"],
                sizeBytes=graph["size_bytes"],
                sha256=graph["sha256"],
                format=ext,
            )
        ],
        reportSourceUrl=graph["report"],
        checksumsUrl=graph["checksums"],
        accuracyEvaluation=dict(
            report_url=board_url, dataset="MediaPipe · regression", images=3
        ),
        benchmark=benchmark(graph, receipt),
        downloadCommand=(
            'O="${O:-$HOME/rdk-models/hand_landmark/v2}"\n'
            + entry["quickstart"]["download"]
            + '\ntest -e "$O/hand.jpg" || curl -fSL https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg -o "$O/hand.jpg"'
        ),
        runtimeCommand=(
            f"bash {sample}/runtime/python/run.sh --target {target} "
            f'--palm-model "$O/{target}/palm/palm.{ext}" '
            f'--landmark-model "$O/{target}/landmark/landmark.{ext}" '
            '--image "$O/hand.jpg" --output-dir "$O/result"'
        ),
    )
    return model


def check_pair(receipt):
    """Keep the regression and performance figures tied to the downloaded graphs."""
    target = receipt["platform"]
    pair = [receipt["graphs"][stage] for stage in ("palm", "landmark")]
    if receipt["metrics"][target]["models"] != [g["sha256"] for g in pair]:
        raise ValueError("Mismatched regression pair")
    for graph in pair:
        if [(r["threads"], r["frames"]) for r in graph["runs"]] != [(1, 500), (2, 500)]:
            raise ValueError("Incomplete runtime measurements")
    if [(r["streams"], r["frames"]) for r in receipt["cpp"]] != [(1, 100), (2, 200)]:
        raise ValueError("Incomplete pipeline measurements")


def render(entries, root, output):
    if output.resolve().parts[-3:] != ("dist-pending-review", "assets", "models"):
        raise ValueError("Expected an isolated pending review")
    targets = {"x5", "s100", "s100p", "s600"}
    if len(entries) != 4 or {e["releasePlatform"].lower() for e in entries} != targets:
        raise ValueError("Expected four board records")
    verified = {
        r["url"]: r["sha256"]
        for r in json.loads((root / "web/readback.json").read_bytes())
    }
    models = []
    for entry in entries:
        if entry["catalogId"] != CATALOG_ID or not entry["dataPending"]:
            raise ValueError("Expected the pending hand landmark record")
        target = entry["releasePlatform"].lower()
        downloads = {d["url"]: d["sha256"] for d in entry["documentedDownloads"]}
        prefix = f"assets/rdk_{target}/hand_landmark"
        staged = root / "web/staged"
        (report,) = (staged / prefix).glob("pair_*/v1/board.json")
        url = BASE + report.relative_to(staged).as_posix()
        data = json.loads(checked(report, verified[url]))
        if data["platform"] != target or len(downloads) != 2:
            raise ValueError("Wrong board receipt")
        check_pair(data)
        for stage in ("palm", "landmark"):
            graph = data["graphs"][stage]
            model = graph["url"]
            if (
                not model.startswith(
                    BASE + f"rdk_{target}/hand_landmark/mediapipe_{stage}_"
                )
                or downloads[model] != graph["sha256"]
                or verified[model] != graph["sha256"]
            ):
                raise ValueError("Wrong graph identity")
            for link in ("report", "checksums"):
                if (
                    not graph[link].startswith(BASE + prefix + "/")
                    or graph[link] not in verified
                ):
                    raise ValueError("Unverified companion")
            models.append(variant(entry, data, stage, url))
        predictions = root / "boards" / target / "run1/cpp-full/hands.json"
        hands = json.loads(checked(predictions, data["equivalence"]["full"]["cpp"]))
        if len(hands) != 2 or any(len(h["landmarks"]) != 21 for h in hands):
            raise ValueError("Expected two 21-point hands")
        photo = base64.b64encode(
            checked(root / "hand.jpg", data["image_sha256"])
        ).decode()
        if target == "x5":
            (output / "hand-x5.svg").write_text(cover(photo, hands))
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    json.dump(
        render(json.load(sys.stdin), args.evidence_root, args.output_dir),
        sys.stdout,
        allow_nan=False,
    )
