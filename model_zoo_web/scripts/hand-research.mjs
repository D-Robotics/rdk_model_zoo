// Opt-in local review only. Keep predictions, images and sample IDs out of the site.
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { accuracyMetricsSchema, accuracyRecords } from './accuracy-metrics.mjs';

const profile = accuracyMetricsSchema.tasks['hand-landmark'];
const stage = values => Object.fromEntries(profile.display.map(m => [m.field, values[m.receipt_field]]));

export function researchMetrics(report, platform, dataset, pins, models) {
  const { fp32, board } = report.pipeline;
  if (report.target !== platform || report.protocol !== 'fh-v1' || report.dataset !== dataset
      || pins.dataset !== dataset || fp32.total !== 3960 || board.total !== 3960
      || models.length !== 2 || JSON.stringify(report[platform].models) !== JSON.stringify(models)
      || JSON.stringify(pins[platform]) !== JSON.stringify(models)
      || JSON.stringify(report.onnx.models) !== JSON.stringify(pins.onnx)) {
    throw new Error('Mismatched full-split receipt for ' + platform);
  }
  return accuracyRecords('hand-landmark', stage(fp32), stage(board));
}

export async function applyLocalResearch(entries, root, docs) {
  const dataset = (await readFile(resolve(root, 'prepare.log'), 'utf8')).trim();
  if (!/^[a-f0-9]{64}$/.test(dataset)) throw new Error('Invalid dataset digest');
  for (const platform of ['x5', 's100', 's100p', 's600']) {
    const items = entries.filter(m => m.releasePlatform === platform.toUpperCase());
    const models = ['palm', 'landmark'].map(stage => items.find(m => m.modelSize === stage).assets[0].sha256);
    const load = name => readFile(resolve(root, platform, name), 'utf8');
    const raw = await load('default.metrics.json');
    if (createHash('sha256').update(raw).digest('hex') !== (await load('default.digest')).trim()) {
      throw new Error('Changed accuracy receipt');
    }
    const report = JSON.parse(raw);
    const metrics = researchMetrics(report, platform, dataset, JSON.parse(await load('default.pins.json')), models);
    const { relative_pass: passed, checks, fp32, board } = report.pipeline;
    if (typeof passed !== 'boolean' || passed !== Object.values(checks).every(Boolean)) {
      throw new Error('Inconsistent research checks');
    }
    // Only emit aggregate fields. Full receipts include per-image failure IDs.
    const filename = 'local-' + platform + '.json';
    await writeFile(resolve(docs, filename), JSON.stringify({
      scope: 'Local non-commercial research only. FreiHAND v2, 3960 images, paired XY pipeline.',
      protocol: report.protocol, platform, models, dataset, fp32: stage(fp32), board: stage(board),
      limits: report.limits, epe_limit: report.epe_limit, checks, passed,
    }, null, 2));
    for (const m of items) {
      if (!m.dataPending) throw new Error('Research data is restricted to pending previews');
      m.accuracyEvaluation = { dataset: 'FreiHAND v2 · local XY', images: 3960,
        report_url: './docs/hand_landmark/' + filename };
      m.benchmark.accuracy = metrics;
      m.description = '请下载同平台的两个模型。推理数据对应所选阶段，端到端耗时采用双手图。精度来自 FreiHAND 3,960 张单手图的双阶段 XY 评测，仅供本地非商业研究。' + (passed ? '通过' : '未通过') + '相对精度门槛。';
      m.descriptionEn = 'Download both stages. Runtime covers the selected graph, latency covers two hands. Pipeline XY on 3,960 FreiHAND images, local non-commercial research only. Relative accuracy checks ' + (passed ? 'passed.' : 'failed.');
    }
  }
}
