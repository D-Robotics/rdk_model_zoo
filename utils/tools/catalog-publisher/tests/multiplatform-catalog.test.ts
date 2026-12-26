// @vitest-environment node
import { resolve } from "node:path";
import { readFile } from "node:fs/promises";
import { describe, expect, it } from "vitest";
import { parse } from "yaml";
import { loadSourcesDocument, readSourceFile, resolvePlatformSources } from "../src/sources";
import { buildMultiplatformCatalog } from "../src/pipeline/multiplatform-catalog";
import { publisherRoot, repositoryCatalog, repositoryRoot } from "./helpers/repository";

describe("multi-platform variant catalog", () => {
  it("groups YOLOv8 sizes into one family card with multi-platform evidence", async () => {
    const catalog = await repositoryCatalog();
    const platformTags = catalog.release.platform_tags!;
    expect(catalog.release.tag).toMatch(/^catalog-v1\.0\.0-[a-f0-9]{16}$/);
    expect(catalog.release.catalog_version).toBe(catalog.release.tag);
    expect(platformTags).toEqual({ x5: "x5-v1.1.3", s: "s-v1.1.2", x3: "x3-v1.1.2" });
    const yolov8 = catalog.models.find((model) => model.id === "yolov8");

    expect(yolov8?.platforms?.map((platform) => platform.platform)).toEqual(["x5", "s", "x3"]);
    expect(yolov8?.platforms?.flatMap((platform) => platform.benchmarks).map((record) => record.variant_id))
      .toEqual(expect.arrayContaining(["yolov8n-detect-640", "yolov8s-detect-640"]));
    const downloads = new Set(catalog.models.flatMap((model) => model.variants ?? [])
      .flatMap((variant) => variant.assets).filter((asset) => asset.url).map((asset) => asset.url));
    expect(catalog.summary.downloadable_asset_count).toBe(downloads.size);
    expect([...downloads].every((url) => /\.(bin|hbm)$/.test(url!))).toBe(true);
  });

  it("groups MobileNet versions into one family card", async () => {
    const catalog = await repositoryCatalog();
    const mobileNet = catalog.models.find((model) => model.id === "mobilenet");

    expect(mobileNet?.platforms?.flatMap((platform) => platform.benchmarks).map((record) => record.variant_id))
      .toEqual(expect.arrayContaining(["mobilenetv1-224", "mobilenetv4-conv-small-224"]));
  });

  it("keeps YOLOv8 detection assets separate from renamed classification models", async () => {
    const catalog = await repositoryCatalog();
    const yolov8 = catalog.models.find((model) => model.id === "yolov8")!;
    const x5 = yolov8.platforms!.find((platform) => platform.platform === "x5")!;
    const regularDetect = x5.variants!.filter((variant) =>
      variant.task === "object-detection" && !variant.name.includes("classification head")
    );
    const classifierHeads = x5.variants!.filter((variant) => variant.assets.some(asset => /_cls_bayese_640x640_/.test(asset.filename)));

    expect(regularDetect).toHaveLength(5);
    expect(regularDetect.map((variant) => variant.assets[0]?.filename)).toEqual(expect.arrayContaining([
      "yolov8n_detect_bayese_640x640_nv12.bin",
      "yolov8s_detect_bayese_640x640_nv12.bin",
      "yolov8m_detect_bayese_640x640_nv12.bin",
      "yolov8l_detect_bayese_640x640_nv12.bin",
      "yolov8x_detect_bayese_640x640_nv12.bin"
    ]));
    expect(classifierHeads).toHaveLength(5);
    expect(classifierHeads.every((variant) => variant.task === "image-classification")).toBe(true);
    expect(classifierHeads.every((variant) => !variant.name.includes("classification head"))).toBe(true);
  });

  it("seeds S hardware rows from assets and preserves each source sample path", async () => {
    const catalog = await repositoryCatalog();
    const yolov8 = catalog.models.find((model) => model.id === "yolov8")!;
    const s = yolov8.platforms!.find((platform) => platform.platform === "s")!;
    const regularDetect = s.variants!.filter((variant) =>
      variant.task === "object-detection" && !variant.name.includes("classification head")
    );

    expect(new Set(regularDetect.map((variant) => variant.hardware))).toEqual(new Set(["s100", "s100p", "s600"]));
    expect(regularDetect.filter((variant) => variant.hardware === "s100p" && variant.assets.length > 0).length).toBeGreaterThan(0);
    expect(regularDetect.filter((variant) => variant.hardware === "s600" && variant.assets.length > 0).length).toBeGreaterThan(0);
    expect(regularDetect.every((variant) => variant.assets.every((entry) => entry.filename.includes("yolov8")))).toBe(true);

    const x3 = yolov8.platforms!.find((platform) => platform.platform === "x3")!;
    const segmentation = x3.variants!.find((variant) => variant.task === "instance-segmentation");
    expect(segmentation?.sample_path).toBe("demos/Instance_Segmentation/YOLOv8-Seg");
  });

  it("does not put a MobileNet backbone asset into the MobileNet classifier card", async () => {
    const catalog = await repositoryCatalog();
    const mobileNet = catalog.models.find((model) => model.id === "mobilenet")!;
    expect(mobileNet.assets.some((entry) => entry.filename.includes("unet_mobilenet"))).toBe(false);
    expect(catalog.models.find((model) => model.id === "unetmobilenet")?.assets)
      .toEqual(expect.arrayContaining([expect.objectContaining({ filename: expect.stringContaining("unet_mobilenet") })]));
  });

  it("preserves the reviewed release inventory across all three platforms", async () => {
    const catalog = await repositoryCatalog();
    const variants = catalog.models.flatMap((model) => model.variants ?? []);

    // The user retired four redundant standalone S YOLO sources on 2026-09-27.
    // The active inventory drops their ten artifacts/eight benchmark rows;
    // canonical grouping changes 603 configurations to 595, with 57 families.
    // On 2026-10-10 the S MobileNetV4 models were replaced (two older builds became six: small and
    // medium 224 on S100, S100P and S600), which moves the totals to 597 variants and 816 benchmark rows.
    // On 2026-10-11 MobileNetV1/V2 were replaced by two widths each on all four targets (one X5 and two
    // S builds per family became eight) and MobileNetV4 Conv-Large 256 was added on all four (+14); the
    // audited X5 benchmark rows of the superseded V1/V2 builds no longer share a variant with an asset
    // and stand alone (+2): 613 variants. The S PTQ reference row of MobileNetV2 became fifteen measured
    // rows: 830 benchmark rows.
    // On 2026-10-12 MobileNetV3 became Large and Small on S100, S100P and S600 only (two older S builds
    // became six, the X5 build was withdrawn): 616 variants. Its S PTQ reference row became six measured
    // rows and the X5 row left with the X5 sample: 834 benchmark rows.
    // On 2026-10-12 LiteAvatar joined with four manual S100 artifacts and no benchmark rows, and on
    // 2026-10-13 Faster R-CNN published eight assets (two per target, no benchmark rows; their
    // download URLs were added later the same day, which changes no counts): 59 families and 628
    // variants, 834 benchmark rows unchanged.
    // On 2026-10-13 LiteAvatar published its S100P and S600 artifact sets (four manual HBM files per
    // target, no download URLs, no benchmark rows): 59 families and 636 variants, 834 benchmark rows
    // unchanged.
    // On 2026-10-13 HobotMot joined both platforms as a CPU tracker family: one dependency asset
    // (pinned upstream source tarball, no benchmarks) per platform, no model variants: 60 families,
    // variants and benchmark rows unchanged.
    // On 2026-10-13 ResNet-18/34/50/101/152 replaced the earlier ResNet artifacts (one X5, three S
    // depths on S100/S600) with twenty measured builds on X5/S100/S100P/S600, and their twenty
    // benchmark rows replaced the X5 ResNet18 and S ResNet152 records: 60 families, 649 variants,
    // 852 benchmark rows.
    // On 2026-10-14 82 YOLOv8 detect/seg/pose/cls and YOLO11 seg/pose/cls builds (X5 all 35, S100 15,
    // S100P 15, S600 17) moved to OSS with SHA-256 and measured records: 35 X5 history records and the
    // 94 S records of those variants (performance and accuracy rows, some without an asset) became one
    // measured record per build. The ten X5 classification assets now share a variant with their measured
    // record instead of standing alone: 60 families, 639 variants, 805 benchmark rows.
    // On 2026-10-15 the remaining 58 S builds (S100 20, S100P 20, S600 18) followed: the 113 S records of
    // those variants became 58 measured records, one per build: 750 benchmark rows, variants unchanged.
    // On 2026-10-15 YOLO26 OBB moved to the 1024x1024 builds the Web publishes: the 10 S records of the
    // old 640x640 builds became 20 measured records (X5, S100, S100P, S600); the 10 X5/S100P OBB assets
    // that stood alone now share a variant with their record: 760 benchmark rows, variants unchanged.
    // On 2026-10-21 ConvNeXt Nano/Pico/Femto bins joined their existing measured X5 variants.
    // YOLOE-11 S100 11m and 11l joined as download-only variants: 641 variants, 760 benchmark rows.
    // On 2026-11-02 ConvNeXt Atto D2 joined as one download-only X5 variant, and OSNet x1.0
    // joined as its own family with four download-only variants (X5, S100, S100P, S600).
    // Neither publication added a benchmark row: 61 families, 646 variants, 760 benchmark rows.
    // The later 2026-11-02 converted batch added 60 download-only variants and no benchmark
    // rows: 52 X5 bins on existing families, plus 8 S HBMs (Depth Anything V2 Small on S100,
    // DINOv2 ViT-S/14 on S100/S100P/S600, and native YOLOv5n/s on S100 and S600):
    // 706 variants.
    // The 2026-11-03 S profiles added nine more download-only variants and no benchmark
    // rows: Faster R-CNN native pairs on S100/S100P/S600, EfficientSAM pairs on S100 and
    // S100P, MobileSAM on S100, ConvNeXt Femto on S100, YOLO26n-Depth on S100, and
    // YOLOE-26n seg on S100: 715 variants.
    // Later the same day added eleven more download-only variants and no benchmark
    // rows: ConvNeXt Femto on S100P, EfficientSAM S600, GoogLeNet int16 on
    // S100/S100P/S600, MODNet on S100/S100P/S600, native YOLOv5n/s on S100P,
    // ConvNeXt Nano on S100, ConvNeXt Femto on S600, and the MobileSAM S100P pair:
    // 726 variants.
    // The next S profiles added six more download-only variants and no benchmark rows:
    // ConvNeXt Pico on S100/S100P/S600, ConvNeXt Nano on S100P and S600, the MobileSAM
    // S600 pair, and YOLO26n-Depth on S100P: 732 variants.
    // The 2026-11-04 develop publications added 151 download-only variants and no
    // benchmark rows from 154 S assets: S-series classifier profiles, CLIP pairs,
    // Depth Anything V2, PP-LiteSeg, YOLO26-Depth, and YOLOE-11/26 seg: 883 variants.
    // LPRNet then added three download-only S variants (S100, S100P, S600) and no
    // benchmark rows. The 2026-11-05 S conversion batch (unet, 3dresnet, fcos,
    // lanenet, vit) added fifteen more download-only variants: 61 families,
    // 901 variants, 760 benchmark rows.
    // Explicit retirement/retention checks below guard more than these totals.
    // SDDF publishes three mixed-precision X5 BINs (S, M, L) directly on OSS.
    // DStereo publishes one X5 BIN and four S HBMs (S100 x2, S600 x2) as
    // download-only variants with no benchmark rows: 63 families, 911 variants
    // and 760 benchmark rows.
    // RTMPose adds nine S-series downloads and no historical benchmark rows.
    // Hand Landmarker adds a palm and landmark pair per board, without benchmark rows.
    // YOLO26 ReID adds ten variants on each of four boards.
    // XFeat adds one artifact per supported board. Its measurements live in Web.
    // YOLO26 SemSeg adds five variants on each of four boards (20),
    // YOLOv5 v7.0 segmentation adds five per board (20), and YOLOv9c/e
    // direct-LTRB segmentation adds four new S100/S100P/S600 variants (44 total).
    const xfeat = catalog.models.find((model) => model.id === "xfeat");
    expect(xfeat?.variants?.map((v) => v.hardware).sort()).toEqual(["s100", "s100p", "s600", "x5"]);
    expect(catalog.models).toHaveLength(66);
    expect(variants).toHaveLength(1022);
    expect(catalog.models.flatMap((model) => model.benchmarks)).toHaveLength(760);
    expect(new Set(variants.map((variant) => variant.hardware)))
      .toEqual(new Set(["x5", "s100", "s100p", "s600", "x3"]));

    const hands = catalog.models.find((model) => model.id === "hand_landmark");
    expect(hands?.download_scripts).toEqual(["samples/vision/hand_landmark/model/download.py"]);
    expect(hands?.assets).toHaveLength(8);
    expect(hands?.variants).toHaveLength(8);
    expect(hands?.benchmarks).toEqual([]);
    for (const board of ["x5", "s100", "s100p", "s600"]) {
      const pair = hands?.variants?.filter((variant) => variant.hardware === board) ?? [];
      expect(pair).toHaveLength(2);
      const prefix = board === "x5" ? "" : board + "/";
      const ext = board === "x5" ? "bin" : "hbm";
      for (const [stage, task] of [["palm", "palm-detection"], ["landmark", "hand-landmark"]]) {
        const assets = pair.find((variant) => variant.task === task)?.assets ?? [];
        expect(assets).toHaveLength(1);
        const asset = assets[0]!;
        expect(asset.sha256).toMatch(/^[0-9a-f]{64}$/);
        expect(asset.filename).toBe(`${prefix}mediapipe_${stage}_${board}.${ext}`);
      }
    }

    const pose = catalog.models.find((model) => model.id === "rtmpose");
    expect(pose?.download_scripts).toEqual(["samples/vision/rtmpose/model/download.sh"]);
    expect(pose?.assets).toHaveLength(9);
    expect(pose?.variants).toHaveLength(9);
    expect(pose?.benchmarks).toEqual([]);
    for (const hardware of ["s100", "s100p", "s600"]) {
      const onBoard = pose?.variants?.filter((row) => row.hardware === hardware);
      expect(onBoard).toHaveLength(3);
      for (const asset of onBoard?.flatMap((row) => row.assets) ?? []) {
        expect(asset.url).toContain(`/rdk_${hardware}/rtmpose/`);
        expect(asset.sha256).toMatch(/^[a-f0-9]{64}$/);
      }
    }

    const dstereo = catalog.models.find((model) => model.id === "dstereo");
    expect(dstereo?.availability).toBe("download");
    expect(dstereo?.download_scripts).toEqual(["samples/vision/dstereo/model/download.sh"]);
    expect(dstereo?.assets).toHaveLength(5);
    expect(dstereo?.variants).toHaveLength(5);
    expect(dstereo?.benchmarks).toEqual([]);
    expect(dstereo?.platforms?.map((platform) => platform.platform)).toEqual(["x5", "s"]);
    const dstereoVariants = dstereo?.variants ?? [];
    expect(dstereoVariants.filter((variant) => variant.hardware === "x5")).toHaveLength(1);
    expect(dstereoVariants.filter((variant) => variant.hardware === "s100")).toHaveLength(2);
    expect(dstereoVariants.filter((variant) => variant.hardware === "s600")).toHaveLength(2);
    expect(dstereoVariants.filter((variant) => variant.hardware === "s100p")).toHaveLength(0);
    expect(dstereoVariants.some((variant) => /v3\.2/i.test(`${variant.id} ${variant.name}`))).toBe(false);
    for (const variant of dstereoVariants) {
      for (const asset of variant.assets) {
        expect(asset.url).toBeTruthy();
        expect(asset.sha256).toMatch(/^[a-f0-9]{64}$/);
      }
    }
    const x5Dstereo = dstereo?.platforms?.find((platform) => platform.platform === "x5");
    const sDstereo = dstereo?.platforms?.find((platform) => platform.platform === "s");
    expect(x5Dstereo?.availability).toBe("download");
    expect(x5Dstereo?.download_scripts).toEqual(["samples/vision/dstereo/model/download.sh"]);
    expect(x5Dstereo?.assets).toHaveLength(1);
    expect(x5Dstereo?.variants).toHaveLength(1);
    expect(x5Dstereo?.benchmarks).toEqual([]);
    expect(sDstereo?.availability).toBe("download");
    expect(sDstereo?.download_scripts).toEqual(["samples/vision/dstereo/model/download.sh"]);
    expect(sDstereo?.assets).toHaveLength(4);
    expect(sDstereo?.variants).toHaveLength(4);
    expect(sDstereo?.benchmarks).toEqual([]);
  });

  it("retires duplicate S YOLO sources while retaining distinct YOLO capabilities", async () => {
    const catalog = await repositoryCatalog();
    const variants = catalog.models.flatMap(model => model.variants ?? []);
    const retired = new Set(["yolo11", "yolo11_pose", "yolo11_seg", "yolov13_imoonlab"]);
    expect(variants.some(variant => retired.has(variant.sample_path?.split("/").at(-1) ?? ""))).toBe(false);
    const evidence = JSON.parse(await readFile(resolve(repositoryRoot,
      "utils/tools/catalog-publisher/tests/fixtures/retired-records.json"), "utf8"));
    // YOLO26 deliberately shares the canonical Ultralytics sample directory.
    expect(catalog.models.some(model => model.id === "yolov26" && model.assets.length > 0)).toBe(true);
    const removedUrls: string[] = evidence.models.flatMap((model: { assets: { url?: string }[] }) =>
      model.assets.map(asset => asset.url).filter(Boolean));
    expect(removedUrls).toHaveLength(10);
    const currentUrls = new Set(variants.flatMap(variant => variant.assets.map(asset => asset.url)));
    expect(removedUrls.some(url => currentUrls.has(url))).toBe(false);
    for (const sample of ["ultralytics_yolo", "yolov5", "yoloe", "yoloworld", "yolo26_depth"]) {
      expect(variants.some(variant => variant.sample_path?.endsWith(`/` + sample)), sample).toBe(true);
    }
  });

  it("keeps the nine YOLOv5 X5 tag artifacts as nine distinct downloadable configs", async () => {
    const catalog = await repositoryCatalog();
    const yolov5 = catalog.models.find((model) => model.id === "yolov5")!;
    const x5 = (yolov5.variants ?? []).filter((variant) => variant.hardware === "x5");

    // yolov5n_tag_v7.0 predates the B7 recovery and rides on its measured row
    // (the benchmark declares that asset_filename explicitly); the B7 recovery
    // restored the other eight (s/m/l/x at tag v2.0 and v7.0) as asset-only
    // rows, because their measured rows declare no asset_filename and the
    // filename tuple (v2.0 -> lv20) never matches the benchmark id tuple
    // (v2 -> lv2). Both row kinds stay; each artifact appears exactly once.
    const expected = [
      "yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin",
      "yolov5s_tag_v2.0_detect_640x640_bayese_nv12.bin",
      "yolov5m_tag_v2.0_detect_640x640_bayese_nv12.bin",
      "yolov5l_tag_v2.0_detect_640x640_bayese_nv12.bin",
      "yolov5x_tag_v2.0_detect_640x640_bayese_nv12.bin",
      "yolov5s_tag_v7.0_detect_640x640_bayese_nv12.bin",
      "yolov5m_tag_v7.0_detect_640x640_bayese_nv12.bin",
      "yolov5l_tag_v7.0_detect_640x640_bayese_nv12.bin",
      "yolov5x_tag_v7.0_detect_640x640_bayese_nv12.bin"
    ];
    const tagAssets = x5.flatMap((variant) =>
      variant.assets.filter((asset) => expected.includes(asset.filename))
    );
    // An omitted or duplicated manifest entry shows up here first: the X5
    // slice must carry each of the nine artifacts exactly once.
    expect(tagAssets.map((asset) => asset.filename).sort()).toEqual([...expected].sort());
    for (const asset of tagAssets) {
      expect(asset.url).toBe(`https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/${asset.filename}`);
    }

    // Exactly one variant row per artifact: a silent re-merge or a duplicated
    // row both break this one-to-one mapping.
    const assetRows = x5.filter((variant) =>
      variant.assets.some((asset) => expected.includes(asset.filename))
    );
    expect(assetRows).toHaveLength(9);
    expect(new Set(assetRows.map((variant) => variant.id)).size).toBe(9);
    expect(assetRows.every((variant) => variant.task === "object-detection")).toBe(true);

    // Only the n size is measured on its asset row (explicit asset_filename);
    // the eight recovered rows are download-only and their measured twins stay
    // asset-less, so neither side silently swallows the other.
    expect(assetRows.filter((variant) => variant.benchmarks.length > 0).map((variant) => variant.id))
      .toEqual(["yolov5n-v7-640-object-detection-x5"]);
    expect(assetRows.filter((variant) => variant.benchmarks.length === 0)).toHaveLength(8);
    const measuredRows = x5.filter((variant) => /^yolov5[nslmx]-v[27]-640-object-detection-x5$/.test(variant.id));
    expect(measuredRows).toHaveLength(9);
    expect(measuredRows.filter((variant) => variant.assets.length > 0).map((variant) => variant.id))
      .toEqual(["yolov5n-v7-640-object-detection-x5"]);

    // The recovery added configurations only: the family total was 44 variants
    // (36 before the recovery + the 8 asset-only rows) and no benchmark moved.
    // The 2026-11-02 native conversions added six more download-only variants
    // (X5 n-v7 and s-v2, and the same two sizes on S100 and S600): 50 variants.
    // S100P native n-v7 and s-v2 add two more: 52 variants.
    // YOLOv5 v7.0 segmentation adds 20 published OSS variants (5 x 4 boards): 72 variants.
    expect(yolov5.variants).toHaveLength(72);
    expect((yolov5.variants ?? []).reduce((count, variant) => count + variant.benchmarks.length, 0)).toBe(49);

    // An asset listed twice in the X5 manifest is silently collapsed by the
    // family merge (uniqueAssets) while still inflating the declared summary,
    // so the manifest itself is guarded here: 185 asset entries, each
    // declared exactly once, matching the reviewed summary count.
    const platformSources = await resolvePlatformSources({
      repositoryRoot,
      sources: await loadSourcesDocument(resolve(publisherRoot, "sources.json"))
    });
    const x5Source = platformSources.find((source) => source.platform === "x5")!;
    const x5Models = parse(await readSourceFile(repositoryRoot, x5Source, `${x5Source.manifestDirectory}/models.yaml`)) as {
      summary: { asset_count: number };
      models: Array<{ id: string; assets: Array<{ filename: string; url?: string }> }>;
    };
    const x5Entries = x5Models.models.flatMap((model) =>
      model.assets.map((asset) => `${model.id}:${asset.filename}`)
    );
    // Qualified manifest identities are unique; different models may legally
    // share a URL, while two URLs cannot make one duplicate identity valid.
    // 190 since HobotMot added its dependency source asset on 2026-10-13; 194 since ResNet replaced
    // its one X5 artifact with the five ResNet-18/34/50/101/152 builds the same day.
    // 197 since ConvNeXt Nano, Pico, and Femto joined the existing Atto bin.
    // 199 since the converted ConvNeXt Atto D2 BIN and the OSNet x1.0 X5 BIN joined
    // on 2026-11-02. 251 after the later converted X5 batch added 52 bins;
    // 252 after the 2026-11-05 ResNet archive build; 256 after DStereo published
    // its X5 v2.7 BIN together with the other reviewed additions.
    expect(new Set(x5Entries).size).toBe(x5Entries.length);
    expect(x5Entries).toHaveLength(287);
    expect(x5Entries.filter((entry) => entry.startsWith("yoloe:") && entry.endsWith("_cls_int16.bin"))).toHaveLength(6);
    expect(x5Entries.filter((entry) => entry.startsWith("yolo26_reid:"))).toHaveLength(10);
    expect(x5Entries.filter((entry) => entry.startsWith("yolo26_semseg:"))).toHaveLength(5);
    expect(x5Entries).toContain("xfeat:xfeat_x5.bin");
    expect(x5Entries).toContain("dstereo:DStereoV2.7_int16.bin");
    expect(x5Entries).toContain("sddf:sddf-s-sf-glu-bpu.bin");
    expect(x5Entries).toContain("sddf:sddf-m-sf-glu-bpu.bin");
    expect(x5Entries).toContain("sddf:sddf-l-sf-glu-bpu.bin");
    expect(x5Models.summary.asset_count).toBe(x5Entries.length);
  });

  it("records where each platform was read from, symmetrically", async () => {
    const catalog = await repositoryCatalog();

    expect(Object.keys(catalog.sources ?? {}).sort()).toEqual(["s", "x3", "x5"]);
    for (const platform of ["x5", "s", "x3"] as const) {
      const record = catalog.sources![platform]!;
      // X5 and S are read from the repository root; the removed X3 tree is
      // read from its pinned commit, so its record keeps the subtree prefix
      // plus the manifest directory the pin carries.
      const pinned = platform === "x3";
      expect(record.kind).toBe(pinned ? "commit" : "worktree");
      expect(record.path).toBe(pinned ? "platforms/x3/release" : ".");
      expect(record.release_tag).toBe(catalog.release.platform_tags![platform]);
      expect(record.manifest_sha256).toMatch(/^[a-f0-9]{64}$/);
    }
  });

  it("stamps every variant with the layout its sample path lives in", async () => {
    const catalog = await repositoryCatalog();
    const { execFile } = await import("node:child_process");
    const { promisify } = await import("node:util");
    const run = promisify(execFile);
    const { stdout } = await run("git", ["-C", repositoryRoot, "rev-parse", "HEAD"], { encoding: "utf8" });
    const head = stdout.trim();

    // X5/S variants link to the exact commit this checkout builds from —
    // resolved from the configured HEAD, never a branch name; X3 variants
    // keep pointing at the pinned commit that preserves their demos.
    for (const variant of catalog.models.flatMap((model) => model.variants ?? [])) {
      const unified = variant.hardware !== "x3";
      expect(variant.source_ref).toBe(unified ? head : "6fcef2b87c12435e11fbd7327ea70d4efd917b1c");
      expect(variant.source_path_prefix).toBe(unified ? "" : "platforms/x3");
      if (!unified) {
        expect(variant.sample_path.startsWith(variant.source_path_prefix!)).toBe(false);
      }
    }
  });

  it("keeps the S 224 classification corrections and the S600 ACT policy", async () => {
    const catalog = await repositoryCatalog();
    const cls = catalog.models.flatMap((model) => model.variants ?? [])
      .filter((variant) => ["s100", "s100p", "s600"].includes(variant.hardware))
      .flatMap((variant) => variant.assets)
      .filter((asset) => /(?:yolov8|yolo11)[nsmlx]_cls_/.test(asset.filename));

    // Three boards x five sizes x two families (YOLOv8 and YOLO11).
    expect(cls).toHaveLength(30);
    expect(cls.every((asset) => asset.filename.includes("_224x224_nv12.hbm"))).toBe(true);
    expect(cls.some((asset) => /_640x640_/.test(asset.filename))).toBe(false);
  });

  it("keeps the published asset totals consistent with the summary", async () => {
    const catalog = await repositoryCatalog();
    const assets = catalog.models.flatMap((model) => model.variants ?? []).flatMap((variant) => variant.assets);
    const unique = new Set(assets.map((asset) => asset.url ?? asset.filename));

    expect(catalog.summary.asset_count).toBe(unique.size);
    expect(catalog.summary.downloadable_asset_count)
      .toBe(new Set(assets.filter((asset) => asset.url).map((asset) => asset.url)).size);
    expect(catalog.summary.sample_count).toBe(catalog.models.length);
    expect(catalog.summary.benchmark_count).toBe(catalog.models.flatMap((model) => model.benchmarks).length);
  });

  it("refuses to build a catalog that is missing a platform distribution", async () => {
    const catalog = await repositoryCatalog();
    const sources = await resolvePlatformSources({
      repositoryRoot,
      sources: await loadSourcesDocument(resolve(publisherRoot, "sources.json"))
    });

    await expect(buildMultiplatformCatalog({
      repositoryRoot,
      sources: sources.filter((source) => source.platform !== "x3")
    })).rejects.toThrow(/missing the x3 platform source/);

    // The complete set still builds, so the failure above is the missing
    // platform and not an artefact of the fixture sources.
    expect(catalog.sources!.x3).toBeDefined();
  });
});
