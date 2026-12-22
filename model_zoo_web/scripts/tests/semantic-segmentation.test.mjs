import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';
import { accuracyRecords, accuracyMetricsSchema } from '../accuracy-metrics.mjs';

const read = file => readFileSync(new URL('../../' + file, import.meta.url), 'utf8');

test('semantic segmentation uses ratios for both metrics across datasets', () => {
  const scores = { miou: 0.45, pixel_accuracy: 0.77 };
  for (const dataset of ['ADE20K', 'Cityscapes', 'VOC']) {
    const rows = accuracyRecords('semseg', scores, scores, { dataset });
    assert.deepEqual(rows.map(row => row.metric), [
      'semantic-mean-iou', 'semantic-mean-iou', 'semantic-pixel-accuracy', 'semantic-pixel-accuracy',
    ]);
    for (const invalid of [{ miou: 0.4 }, { ...scores, miou: 45 }, { ...scores, pixel_accuracy: -1 }]) {
      assert.throws(() => accuracyRecords('semseg', scores, invalid, { dataset }));
      assert.throws(() => accuracyRecords('semseg', invalid, scores, { dataset }));
    }
  }
});

test('semantic labels and facets resolve to the same task and pending metrics', () => {
  const registry = JSON.parse(read('task-registry.json')).tasks.semseg;
  const source = read('src/app.js');
  const block = source.slice(source.indexOf('const TASK_MAP ='), source.indexOf('const DOMAINS ='));
  const tasks = vm.runInNewContext(block + '\nTASK_MAP');
  assert.equal(tasks[registry.label_zh], tasks.semseg);
  assert.equal(tasks[registry.facet_id], tasks.semseg);
  assert.deepEqual({ ...tasks.semseg }, {
    key: 'semseg', domain: registry.group, zh: registry.label_zh, en: registry.label_en,
  });
  const detail = read('src/detail-view.js');
  const start = detail.indexOf('const pendingAccuracyTiles =');
  const pending = vm.runInNewContext(detail.slice(start, detail.indexOf('\n  };', start) + 5) + '\npendingAccuracyTiles');
  assert.deepEqual(Array.from(pending.semseg, row => ({ ...row })),
    accuracyMetricsSchema.tasks.semseg.display.map(({ metric, labels }) => ({ metric, ...labels })));
});

test('pending semantic segmentation tiles retain legacy UNet miou and pixel-accuracy records', () => {
  const detail = read('src/detail-view.js');
  const aliasStart = detail.indexOf('const pendingAccuracyMetricAliases =');
  assert.ok(aliasStart >= 0, 'pendingAccuracyMetricAliases should exist in detail-view.js');
  const aliases = vm.runInNewContext(
    detail.slice(aliasStart, detail.indexOf('\n  };', aliasStart) + 5) + '\npendingAccuracyMetricAliases',
  );
  assert.deepEqual(Array.from(aliases['semantic-mean-iou']), ['miou']);
  assert.deepEqual(Array.from(aliases['semantic-pixel-accuracy']), ['pixel-accuracy']);
  assert.match(detail, /acceptedMetrics\.includes\(row\.metric\)/);
});
