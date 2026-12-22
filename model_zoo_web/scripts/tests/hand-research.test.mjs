import assert from 'node:assert/strict';
import { test } from 'node:test';
import { researchMetrics } from '../hand-research.mjs';

test('full-split research requires both models, matching inputs and nonnegative pixel error', () => {
  const pins = { dataset: 'hash', onnx: ['f', 'g'], x5: ['p', 'l'] };
  const metrics = { total: 3960, 'PCK@0.2': 0.8, 'PCK@0.1': 0.6, 'PCK@0.05': 0.3,
    AUC: 0.5, EPE_px: 9, detection_rate: 0.9 };
  const receipt = { dataset: 'hash', protocol: 'fh-v1', target: 'x5',
    pipeline: { fp32: metrics, board: { ...metrics } },
    onnx: { models: pins.onnx }, x5: { models: pins.x5 } };
  const run = () => researchMetrics(receipt, 'x5', 'hash', pins, pins.x5);
  const result = run();
  assert.equal(result.length, 12);
  assert.equal(result.find(m => m.unit === 'px').value, 9);
  for (const [key, value] of [['EPE_px', -1], ['total', 3959], ['PCK@0.2', 90]]) {
    receipt.pipeline.board[key] = value;
    assert.throws(run);
    receipt.pipeline.board[key] = metrics[key];
  }
  receipt.x5.models = ['other', 'l'];
  assert.throws(run, /Mismatched/);
});
