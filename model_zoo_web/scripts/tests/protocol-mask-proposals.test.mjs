import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';
import { accuracyRecords, boardAccuracyRecords, accuracyMetricsSchema } from '../accuracy-metrics.mjs';

const read = file => readFileSync(new URL('../../' + file, import.meta.url), 'utf8');

test('mask proposals require class-agnostic AP and AR@100', () => {
  const meta = { images: 5000, dataset: 'COCO val2017', evaluation_scope: 'coco_val2017_class_agnostic_masks_top100' };
  const scores = { mask_ap: 0.21, mask_ar100: 0.42 };
  const records = accuracyRecords('mask-proposals', scores, scores, meta);
  assert.deepEqual(records.map(r => r.metric), ['mask-proposal-ap', 'mask-proposal-ap', 'mask-proposal-ar100', 'mask-proposal-ar100']);
  assert.throws(() => accuracyRecords('mask-proposals', scores, { box_ap: 0.3, mask_ap: 0.1 }, meta), /mask_ar100/);
  assert.throws(() => accuracyRecords('mask-proposals', scores, scores, { ...meta, evaluation_scope: 'seg' }), /evaluation_scope/);
  assert.deepEqual(accuracyMetricsSchema.tasks['mask-proposals'].display.map(item => [item.receipt_field, item.field]),
    [['mask_ap', 'mask_ap'], ['mask_ar100', 'mask_ar100']]);
  for (const images of [undefined, 100, String(meta.images), meta.images * 2]) {
    assert.throws(() => accuracyRecords('mask-proposals', scores, scores, { ...meta, images }), /images/);
    assert.throws(() => boardAccuracyRecords('mask-proposals', scores, { ...meta, images }), /images/);
  }
});

test('mask-proposals labels and facets resolve to the same task and pending metrics', () => {
  const registry = JSON.parse(read('task-registry.json')).tasks['mask-proposals'];
  const source = read('src/app.js');
  const block = source.slice(source.indexOf('const TASK_MAP ='), source.indexOf('const DOMAINS ='));
  const tasks = vm.runInNewContext(block + '\nTASK_MAP');
  assert.equal(tasks[registry.label_zh], tasks['mask-proposals']);
  assert.equal(tasks[registry.facet_id], tasks['mask-proposals']);
  assert.deepEqual({ ...tasks['mask-proposals'] }, {
    key: 'mask-proposals', domain: registry.group, zh: registry.label_zh, en: registry.label_en,
  });
  const detail = read('src/detail-view.js');
  const start = detail.indexOf('const pendingAccuracyTiles =');
  const pending = vm.runInNewContext(detail.slice(start, detail.indexOf('\n  };', start) + 5) + '\npendingAccuracyTiles');
  assert.deepEqual(Array.from(pending['mask-proposals'], row => ({ ...row })),
    accuracyMetricsSchema.tasks['mask-proposals'].display.map(({ metric, labels }) => ({ metric, ...labels })));
});
