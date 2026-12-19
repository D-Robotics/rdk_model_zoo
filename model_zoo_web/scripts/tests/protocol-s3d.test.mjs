import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';
import { accuracyRecords, boardAccuracyRecords, accuracyMetricsSchema } from '../accuracy-metrics.mjs';

const read = file => readFileSync(new URL('../../' + file, import.meta.url), 'utf8');

test('stereo AP3D requires the full Chen split and Moderate R40 scope', () => {
  const meta = { images: 3769, dataset: 'kitti-stereo-chen', evaluation_scope: 'kitti_chen_test_3769_r40_moderate' };
  const scores = { ap3d_50: 0.42, ap3d_70: 0.24 };
  const records = accuracyRecords('s3d', scores, scores, meta);
  assert.deepEqual(records.map(r => r.metric), ['stereo-ap3d-50', 'stereo-ap3d-50', 'stereo-ap3d-70', 'stereo-ap3d-70']);
  assert.throws(() => accuracyRecords('s3d', scores, scores, { ...meta, evaluation_scope: 'dev' }), /evaluation_scope/);
  assert.throws(() => accuracyRecords('s3d', scores, { map_50: 0.42 }, meta), /ap3d_50/);
  assert.throws(() => accuracyRecords('s3d', scores, scores, { ...meta, dataset: 'KITTI test' }), /dataset/);
  assert.deepEqual(accuracyMetricsSchema.tasks['s3d'].display.map(item => [item.receipt_field, item.field]),
    [['metrics/ap3d_50', 'ap3d_50'], ['metrics/ap3d_70', 'ap3d_70']]);
  for (const images of [undefined, 100, String(meta.images), meta.images * 2]) {
    assert.throws(() => accuracyRecords('s3d', scores, scores, { ...meta, images }), /images/);
    assert.throws(() => boardAccuracyRecords('s3d', scores, { ...meta, images }), /images/);
  }
});

test('s3d labels and facets resolve to the same task and pending metrics', () => {
  const registry = JSON.parse(read('task-registry.json')).tasks['s3d'];
  const source = read('src/app.js');
  const block = source.slice(source.indexOf('const TASK_MAP ='), source.indexOf('const DOMAINS ='));
  const tasks = vm.runInNewContext(block + '\nTASK_MAP');
  assert.equal(tasks[registry.label_zh], tasks['s3d']);
  assert.equal(tasks[registry.facet_id], tasks['s3d']);
  assert.deepEqual({ ...tasks['s3d'] }, {
    key: 's3d', domain: registry.group, zh: registry.label_zh, en: registry.label_en,
  });
  const detail = read('src/detail-view.js');
  const start = detail.indexOf('const pendingAccuracyTiles =');
  const pending = vm.runInNewContext(detail.slice(start, detail.indexOf('\n  };', start) + 5) + '\npendingAccuracyTiles');
  assert.deepEqual(Array.from(pending['s3d'], row => ({ ...row })),
    accuracyMetricsSchema.tasks['s3d'].display.map(({ metric, labels }) => ({ metric, ...labels })));
});
