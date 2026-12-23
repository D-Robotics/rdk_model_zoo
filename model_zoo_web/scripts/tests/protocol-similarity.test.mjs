import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';
import { accuracyRecords, boardAccuracyRecords, accuracyMetricsSchema } from '../accuracy-metrics.mjs';

const read = file => readFileSync(new URL('../../' + file, import.meta.url), 'utf8');

test('bidirectional retrieval requires both COCO query directions', () => {
  const meta = { images: 5000, captions: 25014, dataset: 'COCO captions val2017', evaluation_scope: 'coco_val2017_5000_images_25014_captions' };
  const keys = ['image_to_text', 'text_to_image'].flatMap(direction =>
    [1, 5, 10].map(k => `${direction}_recall_${k}`));
  const scores = Object.fromEntries(keys.map((key, i) => [key, (i + 1) / 10]));
  for (const captions of [undefined, true, '25014', 25013, 25015]) {
    assert.throws(() => accuracyRecords('similarity', scores, scores, { ...meta, captions }), /captions/);
    assert.throws(() => boardAccuracyRecords('similarity', scores, { ...meta, captions }), /captions/);
  }
  const rows = accuracyRecords('similarity', scores, scores, meta);
  assert.deepEqual(rows.map(row => row.metric), keys.flatMap(k => [k, k].map(v => v.replaceAll('_', '-'))));
  const partial = { ...scores };
  delete partial.text_to_image_recall_10;
  assert.throws(() => accuracyRecords('similarity', scores, partial, meta), /text_to_image_recall_10/);
  assert.throws(() => accuracyRecords('similarity', scores, scores, { ...meta, evaluation_scope: 'test' }), /evaluation_scope/);
  assert.deepEqual(accuracyMetricsSchema.tasks.similarity.display.map(item => [item.receipt_field, item.field]),
    keys.map(key => [key, key]));
  for (const images of [undefined, 100, String(meta.images), meta.images * 2]) {
    assert.throws(() => accuracyRecords('similarity', scores, scores, { ...meta, images }), /images/);
    assert.throws(() => boardAccuracyRecords('similarity', scores, { ...meta, images }), /images/);
  }
});

test('similarity labels and facets resolve to the same task and pending metrics', () => {
  const registry = JSON.parse(read('task-registry.json')).tasks['similarity'];
  const source = read('src/app.js');
  const block = source.slice(source.indexOf('const TASK_MAP ='), source.indexOf('const DOMAINS ='));
  const tasks = vm.runInNewContext(block + '\nTASK_MAP');
  assert.equal(tasks[registry.label_zh], tasks['similarity']);
  assert.equal(tasks[registry.facet_id], tasks['similarity']);
  assert.deepEqual({ ...tasks['similarity'] }, {
    key: 'similarity', domain: registry.group, zh: registry.label_zh, en: registry.label_en,
  });
  const detail = read('src/detail-view.js');
  const start = detail.indexOf('const pendingAccuracyTiles =');
  const pending = vm.runInNewContext(detail.slice(start, detail.indexOf('\n  };', start) + 5) + '\npendingAccuracyTiles');
  assert.deepEqual(Array.from(pending['similarity'], row => ({ ...row })),
    accuracyMetricsSchema.tasks['similarity'].display.map(({ metric, labels }) => ({ metric, ...labels })));
});
