import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { assertPublicDownload, assertSharedSpecs } from '../public-artifacts.cjs';
import { quantizationLabel } from '../oe-compiler-summary.mjs';

test('public filenames retain model versions but exclude build details', () => {
  const asset = filename => ({ filename, url: 'https://example.org/' + filename });
  for (const name of ['depth_anything_v2_small.hbm', 'yolov5n_tag_v7.0.bin', 'mediapipe_palm_s600.hbm']) {
    assertPublicDownload(asset(name));
  }
  for (const token of ['v2_815ee3eaeb6d', '20261103', 'cpuptq', 'o1', 'r02', 'cal32']) {
    assert.throws(() => assertPublicDownload(asset('model_' + token + '.hbm')));
  }
  assert.throws(() => assertPublicDownload({ ...asset('model.bin'), filename: 'other.bin' }));
});

test('shared specifications exclude per-sample additions', () => {
  const source = readFileSync(new URL('../../src/app.js', import.meta.url), 'utf8');
  assertSharedSpecs(source);
  assert.throws(() => assertSharedSpecs(source.replace('<dt>Artifact', '<dt>SHA256SUMS</dt><dt>Artifact')));
});

test('quantization labels use OE node types only for absent or automatic policies', () => {
  const report = counts => ({ quantization: { summary: { dtype_counts: counts } } });
  assert.equal(quantizationLabel(null, report({ 'si8,si16': 2, si32: 1 })), 'INT8/INT16');
  assert.equal(quantizationLabel('SDK native automatic precision', report({ si8: 2, si16: 0 })), 'INT8');
  assert.equal(quantizationLabel(undefined, report({ int16: 2 })), 'INT16');
  assert.equal(quantizationLabel('INT16 activation policy', report({ si8: 2 })), 'INT16 activation policy');
  assert.equal(quantizationLabel('native automatic precision'), 'Auto');
  assert.equal(quantizationLabel(null, report({ uint8: 2, f32: 1 })), null);
});
