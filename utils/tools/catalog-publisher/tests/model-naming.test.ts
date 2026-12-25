// @vitest-environment node
import { describe, expect, it } from "vitest";
import { repositoryCatalog } from "./helpers/repository";
import { officialFamilyName, officialYoloName, stripHardwareSuffix } from "../src/catalog/model-naming";


describe("official model naming", () => {
  it("keeps the v only for the YOLO majors that officially use it", () => {
    // samples/vision/ultralytics_yolo/README.md publishes:
    //   YOLOv5u / YOLOv8 / YOLOv9 / YOLOv10 / YOLO11 / YOLO12 / YOLO13
    // and ultralytics_yolo26/README.md publishes "YOLO26".
    expect([5, 8, 9, 10].map((version) => officialYoloName(String(version))))
      .toEqual(["YOLOv5", "YOLOv8", "YOLOv9", "YOLOv10"]);
    expect([11, 12, 13, 26].map((version) => officialYoloName(String(version))))
      .toEqual(["YOLO11", "YOLO12", "YOLO13", "YOLO26"]);
  });

  it("corrects family names that disagree with the sample README title", () => {
    expect(officialFamilyName("resnet18", "Resnet18")).toBe("ResNet18");
    expect(officialFamilyName("paddle_ocr", "PaddleOCR v6")).toBe("PaddleOCR");
    // Unknown families keep the name published by their manifest.
    expect(officialFamilyName("convnext", "ConvNeXt")).toBe("ConvNeXt");
  });

  it("removes trailing hardware and input-size qualifiers without eating the model name", () => {
    expect(stripHardwareSuffix("YOLOv8n Detect 640x640 on RDK S100")).toBe("YOLOv8n Detect");
    expect(stripHardwareSuffix("SigLIP base patch16 224 on RDK S100P")).toBe("SigLIP base patch16 224");
    expect(stripHardwareSuffix("YOLOv10n Detect 640x640")).toBe("YOLOv10n Detect");
    // A name that is only a qualifier must not collapse to nothing.
    expect(stripHardwareSuffix("on RDK S100")).toBe("on RDK S100");
    // A model version such as YOLO26 is not an input size.
    expect(stripHardwareSuffix("YOLO26n Detect 640x640")).toBe("YOLO26n Detect");
  });
});

describe("production catalog naming", () => {
  it("publishes official names and one card per model family", async () => {
    const catalog = await repositoryCatalog();
    const nameById = new Map(catalog.models.map((model) => [model.id, model.name]));

    expect(nameById.get("yolov26")).toBe("YOLO26");
    expect(nameById.get("yolov11")).toBe("YOLO11");
    expect(nameById.get("yolov12")).toBe("YOLO12");
    expect(nameById.get("yolov13")).toBe("YOLO13");
    expect(nameById.get("yolov8")).toBe("YOLOv8");
    expect(nameById.get("yolov5")).toBe("YOLOv5");

    // ResNet across release lines aggregates into ONE family card (X3, X5 and
    // S all publish `resnet`; S once published resnet18/50/152), exactly like
    // MobileNet v1-v4; 3dresnet and unet resnet* backbones stay separate.
    expect(nameById.get("resnet")).toBe("ResNet");
    const resnet = catalog.models.find((model) => model.id === "resnet");
    const resnetHardware = new Set((resnet?.variants ?? []).map((variant) => variant.hardware));
    expect([...resnetHardware].sort()).toEqual(["s100", "s100p", "s600", "x3", "x5"]);
    expect(nameById.get("resnet18")).toBeUndefined();
    expect(nameById.get("resnet50")).toBeUndefined();
    expect(nameById.get("resnet152")).toBeUndefined();
    expect(nameById.get("3dresnet")).toBe("3D ResNet-18");

    // Two sample slugs publishing one model must not become two identical cards.
    const names = catalog.models.map((model) => model.name);
    const duplicates = names.filter((name, index) => names.indexOf(name) !== index);
    expect(duplicates).toEqual([]);

    const paddleocr = catalog.models.find((model) => model.name === "PaddleOCR");
    const hardware = new Set((paddleocr?.variants ?? []).map((variant) => variant.hardware));
    expect(paddleocr?.id).toBe("paddleocr");

    // A task id must be one the catalog knows. The S manifest once labelled
    // YOLO26 OBB "oriented-object-detection", which taskFor() could not match,
    // so OBB rows fell back to the detection task and appeared inside the
    // detection table.
    const yolo26 = catalog.models.find((model) => model.id === "yolov26");
    const tasks = new Set((yolo26?.variants ?? []).map((variant) => variant.task));
    for (const task of tasks) {
      expect(["object-detection", "instance-segmentation", "pose-estimation",
        "image-classification", "monocular-depth-estimation",
        "oriented-bounding-box-detection", "person-reidentification",
        "semantic-segmentation"]).toContain(task);
    }
    expect(tasks.has("oriented-bounding-box-detection")).toBe(true);
    const semseg = (yolo26?.variants ?? []).filter((variant) => variant.task === "semantic-segmentation");
    expect(semseg).toHaveLength(20);
    for (const hardware of ["x5", "s100", "s100p", "s600"]) {
      expect(semseg.filter((variant) => variant.hardware === hardware)).toHaveLength(5);
    }
    const reid = (yolo26?.variants ?? []).filter((variant) => variant.task === "person-reidentification");
    expect(reid).toHaveLength(40);
    for (const hardware of ["x5", "s100", "s100p", "s600"]) {
      expect(reid.filter((variant) => variant.hardware === hardware)).toHaveLength(10);
    }
    const obbVariants = (yolo26?.variants ?? []).filter((variant) => variant.task === "oriented-bounding-box-detection");
    expect(obbVariants.length).toBeGreaterThan(0);
    for (const variant of obbVariants) {
      expect(variant.task).not.toBe("object-detection");
    }
    expect([...hardware].sort()).toEqual(["s100", "s100p", "s600", "x3", "x5"]);
  });
});
