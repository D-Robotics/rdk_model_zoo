"""Verify the RDK X5 Qwen3.5-0.8B multimodal catalog contract and guardrails."""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import yaml

SCRIPT = Path(__file__).resolve().parents[1] / 'build_catalog.py'
SPEC = importlib.util.spec_from_file_location('x5_multimodal_catalog', SCRIPT)
catalog = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(catalog)


class X5MultimodalLLMTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / 'model_zoo_web/data'
        self.path = self.data / 'llm/qwen/qwen3-5-0-8b/vlm.yaml'
        self.record = yaml.safe_load((catalog.DATA_ROOT / 'llm/qwen/qwen3-5-0-8b/vlm.yaml').read_text())
        self.record.pop('sample_revision')
        self.sample = self.root / 'samples/llm/qwen3_5-0_8b'
        shutil.copytree(catalog.ROOT / 'samples/llm/qwen3_5-0_8b', self.sample,
                        ignore=shutil.ignore_patterns('__pycache__', 'build'))
        self.cover = self.root / self.record['official_cover']['file']
        self.cover.parent.mkdir(parents=True)
        for field in ('file', 'provenance'):
            shutil.copyfile(catalog.ROOT / self.record['official_cover'][field],
                            self.root / self.record['official_cover'][field])
        for field, value in [('ROOT', self.root), ('DATA_ROOT', self.data)]:
            patch = mock.patch.object(catalog, field, value)
            patch.start()
            self.addCleanup(patch.stop)

    def edit(self, key, transform):
        path = self.root / self.record['variants'][0]['platforms'][0][key]
        value = json.loads(path.read_text())
        transform(value)
        path.write_text(json.dumps(value))

    def validate(self):
        return catalog.validate_record(self.record, self.path)

    def test_valid_x5_multimodal_record_passes(self):
        result = self.validate()
        self.assertEqual(len(result['variants']), 1)
        self.assertEqual(result['variants'][0]['platforms'][0]['platform'], 'x5')

    def test_requires_canonical_web_oss_zip_url(self):
        self.edit('model_manifest', lambda x: x['availability'].update(
            package_url='https://huggingface.co/ShockleyWong/Qwen3.5-0.8B-RDK-X5-GGUF/resolve/main/qwen3.5-0.8b-x5-s8.gguf'))
        with self.assertRaisesRegex(catalog.CatalogError, 'canonical Web OSS X5 ZIP'):
            self.validate()

    def test_requires_verified_anonymous_https_and_zip_crc(self):
        self.edit('model_manifest', lambda x: x['availability']['verification'].update(zip_crc='pending'))
        with self.assertRaisesRegex(catalog.CatalogError, 'SHA256 and CRC verification'):
            self.validate()

    def test_requires_measured_board_result(self):
        self.edit('board_result', lambda x: x.update(status='not-run'))
        with self.assertRaisesRegex(catalog.CatalogError, 'board status must be measured'):
            self.validate()

    def test_requires_vision_bpu_files(self):
        self.edit('model_manifest', lambda x: x.update(files=[a for a in x['files'] if a['role'] != 'vision-bpu']))
        with self.assertRaisesRegex(catalog.CatalogError, 'incomplete X5 multimodal'):
            self.validate()

    def test_rejects_mismatched_cover_provenance(self):
        prov_path = self.root / self.record['official_cover']['provenance']
        prov = json.loads(prov_path.read_text())
        prov['sha256'] = '0' * 64
        prov_path.write_text(json.dumps(prov))
        with self.assertRaisesRegex(catalog.CatalogError, 'banner provenance mismatch'):
            self.validate()


if __name__ == '__main__':
    unittest.main()
