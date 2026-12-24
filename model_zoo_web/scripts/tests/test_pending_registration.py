import importlib.util
import json
import os
import unittest
from unittest import mock
from pathlib import Path

import yaml


SCRIPT = Path(__file__).resolve().parents[1] / "build_catalog.py"
SPEC = importlib.util.spec_from_file_location("pending_catalog", SCRIPT)
catalog = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(catalog)

CLIP = catalog.DATA_ROOT / "vision/clip/clip/similarity.yaml"


def document_only_clip():
    """Freeze the document-only state independently of later CLIP conversions."""
    record=yaml.safe_load(CLIP.read_text(encoding='utf-8'))
    record.pop('variants',None)
    record.pop('model_license',None)
    return record


class PendingRegistrationTest(unittest.TestCase):
    def test_board_panel_binds_both_inputs_result_and_banner(self):
        path = catalog.DATA_ROOT / "vision/dstereo/dstereo/depth.yaml"
        record = yaml.safe_load(path.read_text())
        hero = record["hero_visual"]
        revision = record["sample_revision"]
        receipt = json.loads((catalog.ROOT / hero["predictions_source"]).read_text())

        def validate():
            catalog._validate_hero_visual(record, str(path), revision,
                                          lambda source, label: catalog.blob_text(source, label, revision))

        validate()
        for changes, error in (
            ({"right_input": receipt["result"], "result": receipt["right_input"]}, "right_input"),
            ({"board": "x5-8g", "variant": "v2.4"}, "board.*platform"),
            ({"board": "x5-8g"}, "board.*platform"),
            ({"variant": "v2.4"}, "model_file.*variant"),
            ({"result": receipt["result"].replace("s600", "s100")}, "result.*expected"),
            ({"platform": "x5", "board": "x5-8g"}, "documented download"),
        ):
            with self.subTest(changes=changes), mock.patch.dict(receipt, changes), \
                    mock.patch.object(catalog.json, "loads", return_value=receipt):
                with self.assertRaisesRegex(catalog.CatalogError, error):
                    validate()

        for name, identity in receipt["files"].items():
            with self.subTest(name=name), mock.patch.dict(identity, sha256="0" * 64), \
                    mock.patch.object(catalog.json, "loads", return_value=receipt):
                with self.assertRaisesRegex(catalog.CatalogError, "identity mismatch"):
                    validate()
        with mock.patch.dict(receipt, checkpoint_sha256="0" * 64), \
                mock.patch.object(catalog.json, "loads", return_value=receipt):
            with self.assertRaisesRegex(catalog.CatalogError, "documented download"):
                validate()

    def test_host_cover_retains_its_actual_inference_revision(self):
        path = catalog.DATA_ROOT / "vision/convnext/convnext/cls.yaml"
        record = yaml.safe_load(path.read_text())
        self.assertNotEqual(record["sample_revision"], record["hero_visual"]["commit"])
        catalog._validate_hero_visual(record, str(path), record["sample_revision"], None)

    def test_host_cover_rejects_relabeling_saved_predictions(self):
        path = catalog.DATA_ROOT / "vision/convnext/convnext/cls.yaml"
        record = yaml.safe_load(path.read_text())
        record["hero_visual"]["commit"] = record["sample_revision"]
        with self.assertRaisesRegex(catalog.CatalogError, "commit does not match the inference record"):
            catalog._validate_hero_visual(record, str(path), record["sample_revision"], None)

    def test_pending_record_uses_its_revision_without_a_live_sample_ref(self):
        record = yaml.safe_load(CLIP.read_text(encoding="utf-8"))
        with mock.patch.dict(os.environ, {catalog.SAMPLE_REF_ENV: "missing-live-branch"}):
            normalized = catalog.validate_record(record, CLIP)
        self.assertEqual(normalized["sample_revision"], record["sample_revision"])

    def test_upstream_repositories_reject_weight_downloads_and_duplicate_urls(self):
        record = yaml.safe_load(CLIP.read_text(encoding="utf-8"))
        source = "samples/vision/clip/README.md"
        for url in ["https://github.com/example/model/releases/download/v1/model.pt",
                    "https://github.com/example/model/model.pth"]:
            with self.subTest(url=url):
                record["upstream"] = [{"kind": "repository", "name": "example/model", "url": url, "source": source}]
                with self.assertRaisesRegex(catalog.CatalogError, "repository.*download"):
                    catalog.validate_record(record, CLIP)
        yolov5 = yaml.safe_load((catalog.DATA_ROOT / "vision/yolov5/yolov5/detect.yaml").read_text())
        record["upstream"] = [yolov5["upstream"][0]] * 2
        with self.assertRaisesRegex(catalog.CatalogError, "duplicate upstream"):
            catalog.validate_record(record, CLIP)

    def test_verified_identity_record_has_no_measurements(self):
        record = document_only_clip()
        self.assertEqual(record["registration"], "pending")
        self.assertNotIn("variants", record)
        normalized = catalog.validate_record(record, CLIP)
        self.assertEqual(normalized["variants"], [])
        self.assertTrue(normalized["supported_platforms"])
        self.assertEqual(normalized["sample_revision"], "7a97c1780b0cfa131ff0007d662e255e5e41c12e")

    def test_sourced_benchmark_must_appear_in_the_cited_file(self):
        record = yaml.safe_load(CLIP.read_text(encoding="utf-8"))
        record["sourced_benchmarks"] = [{
            "id": "clip",
            "platform": "x5",
            "metric": "latency",
            "value": 12345.67,
            "unit": "ms",
            "source": "docs/release/x5/models.yaml",
        }]
        with self.assertRaisesRegex(catalog.CatalogError, "is not in the source file"):
            catalog.validate_record(record, CLIP)

    def test_pending_record_rejects_variants(self):
        record = document_only_clip()
        record["variants"] = [{"size": "base"}]
        with self.assertRaisesRegex(catalog.CatalogError, "must not include variants"):
            catalog.validate_record(record, CLIP)

    def test_clip_identity_keeps_its_verified_converted_components(self):
        record=yaml.safe_load(CLIP.read_text(encoding='utf-8'))
        self.assertEqual(record['model_license']['scope'],'model')
        normalized=catalog.validate_record(record,CLIP)
        converted=[platform for variant in normalized['variants']for platform in variant['platforms']if platform['status']=='converted']
        self.assertEqual({platform['platform']for platform in converted},{'s100','s100p','s600'})
        for platform in converted:
            self.assertEqual({component['role']for component in platform['artifact']['components']},{'image','text'})
            self.assertNotIn('accuracy',platform)
            self.assertNotIn('performance',platform)

    def test_catalog_keeps_released_rows_and_counts_pending_rows(self):
        with mock.patch.dict(os.environ, {catalog.SAMPLE_REF_ENV: "7a97c1780b0cfa131ff0007d662e255e5e41c12e"}):
            payload, _ = catalog.build_catalog()
        built = yaml.safe_load(payload)
        pending = [model for model in built["models"] if model.get("registration") == "pending"]
        released = [model for model in built["models"] if model.get("registration") != "pending"
                    and any(platform["status"] == "released"
                            for variant in model["variants"] for platform in variant["platforms"])]
        # Native Gemma and legacy MiniCPM5 registrations have been retired;
        # their official profiles are counted separately from pending records.
        self.assertGreaterEqual(len(pending), 51)
        self.assertGreaterEqual(len(released), 18)
        self.assertEqual(built["pending_count"], len(pending))
        self.assertEqual(built["demo_count"], sum(platform["status"] == "demo"
                         for model in built["models"] for variant in model["variants"]
                         for platform in variant["platforms"]))
        self.assertTrue(all(
            platform["status"] == "released"
            for model in released
            for variant in model["variants"]
            for platform in variant["platforms"]
        ))
        self.assertTrue(all(not model["variants"] or model.get("model_license", {}).get("scope") == "model" for model in pending))


if __name__ == "__main__":
    unittest.main()
