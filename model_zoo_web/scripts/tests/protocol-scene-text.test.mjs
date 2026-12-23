import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';
import { accuracyRecords, boardAccuracyRecords, accuracyMetricsSchema } from '../accuracy-metrics.mjs';

const read = file => readFileSync(new URL('../../' + file, import.meta.url), 'utf8');

test('scene text requires the full validation split and ProbIoU protocol', () => {
  const scores = { map_50: 0.73, map_50_95: 0.48 };
  const meta = { dataset: 'COCO-Text + HierText val', images: 6651, evaluation_scope: 'scene_text_val_6651_probiou' };
  assert.deepEqual(accuracyMetricsSchema.tasks['scene-text'].display.map(item => [item.receipt_field, item.field]),
    [['map_50', 'map_50'], ['map_50_95', 'map_50_95']]);
  const incomplete = { map_50: 0.73 };
  assert.throws(() => accuracyRecords('scene-text', scores, incomplete, meta));
  assert.throws(() => accuracyRecords('scene-text', incomplete, scores, meta));
  assert.throws(() => boardAccuracyRecords('scene-text', incomplete, meta));
  assert.equal(accuracyRecords('scene-text', scores, scores, meta).length, 4);
  for (const invalid of [{ images: 100 }, { images: '6651' }, { dataset: 'DOTA' }, { evaluation_scope: 'iou' }]) {
    assert.throws(() => accuracyRecords('scene-text', scores, scores, { ...meta, ...invalid }));
    assert.throws(() => boardAccuracyRecords('scene-text', scores, { ...meta, ...invalid }));
  }
});

test('scene-text labels and facets resolve to the same task and pending metrics', () => {
  const registry = JSON.parse(read('task-registry.json')).tasks['scene-text'];
  const source = read('src/app.js');
  const block = source.slice(source.indexOf('const TASK_MAP ='), source.indexOf('const DOMAINS ='));
  const tasks = vm.runInNewContext(block + '\nTASK_MAP');
  assert.equal(tasks[registry.label_zh], tasks['scene-text']);
  assert.equal(tasks[registry.facet_id], tasks['scene-text']);
  assert.deepEqual({ ...tasks['scene-text'] }, {
    key: 'scene-text', domain: registry.group, facet: registry.facet_id, zh: registry.label_zh, en: registry.label_en,
  });
  const detail = read('src/detail-view.js');
  const start = detail.indexOf('const pendingAccuracyTiles =');
  const pending = vm.runInNewContext(detail.slice(start, detail.indexOf('\n  };', start) + 5) + '\npendingAccuracyTiles');
  assert.deepEqual(Array.from(pending['scene-text'], row => ({ ...row })),
    accuracyMetricsSchema.tasks['scene-text'].display.map(({ metric, labels }) => ({ metric, ...labels })));
});
