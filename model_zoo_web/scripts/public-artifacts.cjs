const assert = require('node:assert/strict');
const path = require('node:path');

// Only public downloads are renamed. Historical asset IDs and bundle members
// must still resolve in the pinned sample revision.
function assertPublicDownload(asset) {
  const name = path.posix.basename(decodeURIComponent(new URL(asset.url).pathname));
  assert.equal(asset.filename, name, 'The displayed filename must match the download');
  assert.doesNotMatch(name,
    /(?:^|[-_.])(?:20\d{6}|[0-9a-f]{12,64}|sha256(?:sums)?|cpuptq|defaultptq|cal\d+|o[0-3]|r\d{2})(?=[-_.]|$)/i,
    `Move build identifiers out of the download filename: ${name}`);
}

function assertSharedSpecs(source) {
  const grids = [...source.matchAll(/<dl class="spec-grid">([\s\S]*?)<\/dl>/g)];
  assert.equal(grids.length, 1, 'Use one shared technical specifications template');
  const grid = grids[0][1];
  assert.doesNotMatch(grid, /sha-?256|checksums?|catalogId|poseProfile/i);
  assert.deepEqual([...grid.matchAll(/<dt>(.*?)<\/dt>/g)].map(m => m[1]),
    ['Variant', 'Target Hardware', 'Input Shape', 'Precision', 'Artifact', 'Eval Dataset', 'Sample Path'],
    'Keep model-specific content in the description or evaluation report');
}

module.exports = { assertPublicDownload, assertSharedSpecs };
