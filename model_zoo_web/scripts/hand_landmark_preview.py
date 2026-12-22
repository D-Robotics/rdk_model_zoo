"""Build an offline review page from verified board receipts and landmark predictions."""

import argparse
import base64
import hashlib
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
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


def attach(directory, record, results, photo, page):
    """Only enrich the isolated local preview. Never write to the release build."""
    path = directory / "data.js"
    prefix = "window.MODEL_DATA = "
    catalog = json.loads(
        path.read_text().removeprefix(prefix).rstrip().removesuffix(";")
    )
    if (
        directory.resolve().name != "dist-pending-review"
        or catalog["catalog"]["status"] != "pending-review"
    ):
        raise ValueError("Expected an isolated pending review")
    entries = [m for m in catalog["models"] if m["catalogId"] == record["id"]]
    if len(entries) != 4 or {m["releasePlatform"].lower() for m in entries} != set(
        results
    ):
        raise ValueError("Expected four platform entries")
    for m in entries:
        t = m["releasePlatform"].lower()
        result = results[t]
        graphs = list(result["graphs"].values())
        if not m["dataPending"] or {g["sha256"] for g in graphs} != {
            d["sha256"] for d in m["documentedDownloads"]
        }:
            raise ValueError("Candidate download mismatch")
        m["localReview"] = dict(graphs=graphs, cpp=result["cpp"], board=result["board"])
        m["coverImage"] = f"hand-{t}.svg"
        m["coverLabel"] = "C++ · " + t.upper()
        (directory / m["coverImage"]).write_text(cover(photo, result["hands"]))
    (directory / "hand-landmark.html").write_text(page)
    payload = prefix + json.dumps(catalog, ensure_ascii=False, indent=2) + ";\n"
    path.write_text(payload)
    index = directory / "index.html"
    version = hashlib.sha256(payload.encode()).hexdigest()[:10]
    index.write_text(
        re.sub(r"data\.js\?v=[a-f0-9]+", "data.js?v=" + version, index.read_text())
    )


def render(receipts, boards, image, review_dir=None):
    candidate = (
        ROOT / "candidates/vision/hand_landmark/mediapipe_hands/hand-landmark.yaml"
    )
    record = yaml.safe_load(candidate.read_text())
    downloads = {item["url"]: item["sha256"] for item in record["documented_downloads"]}
    verified = {
        r["url"]: r["sha256"]
        for r in json.loads((receipts / "readback.json").read_text())
    }
    results = {}
    for item in record["supported_platforms"]:
        target = item["platform"]
        prefix = f"assets/rdk_{target}/hand_landmark"
        (report,) = (receipts / "staged" / prefix).glob("pair_*/v1/board.json")
        url = BASE + report.relative_to(receipts / "staged").as_posix()
        data = json.loads(checked(report, verified[url]))
        if data["platform"] != target:
            raise ValueError("Wrong board receipt")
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
        predictions = boards / target / "run1/cpp-full/hands.json"
        hands = json.loads(checked(predictions, data["equivalence"]["full"]["cpp"]))
        if len(hands) != 2 or any(len(hand["landmarks"]) != 21 for hand in hands):
            raise ValueError("Expected two 21-point hands")
        photo = base64.b64encode(checked(image, data["image_sha256"])).decode()
        results[target] = dict(
            board=url,
            hands=hands,
            graphs=data["graphs"],
            cpp=data["cpp"],
            metrics=data["metrics"],
        )
    template = Path(__file__).with_suffix(".html").read_text()
    serialized = json.dumps(results, allow_nan=False).replace("<", r"\u003c")
    page = template.replace("__RESULTS__", serialized).replace("__PHOTO__", photo)

    if review_dir:
        attach(review_dir, record, results, photo, page)
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["receipts", "boards", "image", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--review-dir", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        render(args.receipts, args.boards, args.image, args.review_dir)
    )
