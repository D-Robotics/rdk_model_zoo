import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { test } from 'node:test';
import vm from 'node:vm';
import { textDemoEntry } from '../llm-demo.mjs';

const webRoot = resolve(import.meta.dirname, '../..');
const record = JSON.parse(execFileSync('python3', ['-c', `import json,pathlib,yaml,sys
print(json.dumps(yaml.safe_load(pathlib.Path(sys.argv[1]).read_text())))`,
  resolve(webRoot, 'data/llm/qwen/qwen3-5-0-8b/vlm.yaml')], { encoding: 'utf8' }));
const detail = await readFile(resolve(webRoot, 'src/detail-view.js'), 'utf8');

test('X5 Qwen3.5-0.8B multimodal builds verified OSS bundle and X5 runtime card', async t => {
  const outputRoot = await mkdtemp(resolve(tmpdir(), 'qwen35-x5-web-'));
  t.after(() => rm(outputRoot, { recursive: true, force: true }));
  const variant = record.variants[0];
  const entry = await textDemoEntry({
    record,
    variant,
    release: variant.platforms[0],
    webRoot,
    outputRoot,
    id: 'qwen-qwen3-5-0-8b-vlm-qwen3-5-0-8b-s8-x5',
    coverFilename: 'qwen-qwen3-5-0-8b-vlm.png',
  });
  const { model, properties } = entry;
  const manifest = model.deployment.artifactManifest;
  assert.equal(model.releaseStatus, 'official');
  assert.equal(model.releasePlatform, 'X5');
  assert.equal(model.hardware, 'RDK X5');
  assert.deepEqual(model.platforms, ['X5']);
  assert.equal(model.taskId, 'vision-language-model');
  assert.equal(model.deployment.boardStatus, 'measured');
  assert.equal(model.boardMeasurements.status, 'measured');
  assert.equal(model.officialBenchmark.metrics.vision_ms, 910);
  assert.equal(model.officialBenchmark.metrics.decode_tokens_per_second, 14.9);
  assert.equal(model.assets[0].url, manifest.availability.package_url);
  assert.match(model.assets[0].url, /^https:\/\/model-zoo-web\.oss-cn-beijing\.aliyuncs\.com\/rdk_x5\/qwen3_5-0_8b\/qwen3\.5-0\.8b-rdk-x5\.zip$/);
  assert.equal(model.assets[0].sha256, manifest.availability.sha256);
  assert.equal(properties.sdkRuntime, 'llama.cpp + X5 BPU');
  assert.match(model.quickStart[0].command, /download_model\.sh/);
  assert.match(model.quickStart[1].command, /run\.sh see/);
  const context = { window: { HubI18n: { locale: 'zh' }, MODEL_PROPERTIES: { [model.id]: properties } } };
  vm.runInNewContext(detail, context);
  const html = context.window.ModelDetail.render({
    model,
    models: [model],
    data: { release: { compatibility: { hardware: 'RDK X5' } } },
  });
  assert.match(html, /llama\.cpp \+ X5 BPU/);
  assert.match(html, /14\.9/);
  assert.match(html, /4400/);
  const files = execFileSync('tar', ['-tzf', resolve(outputRoot, model.sourceArchive)], { encoding: 'utf8' });
  assert.match(files, /mtmd-bpu\.cpp/);
  assert.doesNotMatch(files, /\.(gguf|bin|hbm|so|pyc)(\n|$)/);
});
