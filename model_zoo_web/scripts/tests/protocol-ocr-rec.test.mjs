import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';
import { accuracyRecords, boardAccuracyRecords, accuracyMetricsSchema } from '../accuracy-metrics.mjs';

const read = file => readFileSync(new URL('../../' + file, import.meta.url), 'utf8');

test('word recognition separates exact and casefold accuracy on IIIT5K', () => {
  const meta = { images: 3000, dataset: 'IIIT5K', evaluation_scope: 'iiit5k_test_3000_lexicon_free' };
  const scores = { exact_accuracy: 0.5, casefold_accuracy: 0.7 };
  const records = accuracyRecords('ocr-rec', scores, scores, meta);
  assert.deepEqual(records.map(r => r.metric), ['ocr-word-exact', 'ocr-word-exact', 'ocr-word-casefold', 'ocr-word-casefold']);
  assert.throws(() => accuracyRecords('ocr-rec', scores, { exact_accuracy: 0.3 }, meta), /casefold_accuracy/);
  assert.throws(() => accuracyRecords('ocr-rec', scores, scores, { ...meta, evaluation_scope: 'train' }), /evaluation_scope/);
  assert.deepEqual(accuracyMetricsSchema.tasks['ocr-rec'].display.map(item => [item.receipt_field, item.field]),
    [['exact_accuracy', 'exact_accuracy'], ['casefold_accuracy', 'casefold_accuracy']]);
  for (const images of [undefined, 100, String(meta.images), meta.images * 2]) {
    assert.throws(() => accuracyRecords('ocr-rec', scores, scores, { ...meta, images }), /images/);
    assert.throws(() => boardAccuracyRecords('ocr-rec', scores, { ...meta, images }), /images/);
  }
});

test('ocr-rec labels and facets resolve to the same task and pending metrics', () => {
  const registry = JSON.parse(read('task-registry.json')).tasks['ocr-rec'];
  const source = read('src/app.js');
  const block = source.slice(source.indexOf('const TASK_MAP ='), source.indexOf('const DOMAINS ='));
  const tasks = vm.runInNewContext(block + '\nTASK_MAP');
  assert.equal(tasks[registry.label_zh], tasks['ocr-rec']);
  assert.equal(tasks[registry.facet_id], tasks['ocr-rec']);
  assert.deepEqual({ ...tasks['ocr-rec'] }, {
    key: 'ocr-rec', domain: registry.group, zh: registry.label_zh, en: registry.label_en,
  });
  const detail = read('src/detail-view.js');
  const start = detail.indexOf('const pendingAccuracyTiles =');
  const pending = vm.runInNewContext(detail.slice(start, detail.indexOf('\n  };', start) + 5) + '\npendingAccuracyTiles');
  assert.deepEqual(Array.from(pending['ocr-rec'], row => ({ ...row })),
    accuracyMetricsSchema.tasks['ocr-rec'].display.map(({ metric, labels }) => ({ metric, ...labels })));
});
