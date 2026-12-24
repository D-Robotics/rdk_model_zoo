// Normalize the frozen X5 and Nash compiler summaries at build time. Keep the
// archived compiler JSON byte-identical to the public companion.
export function compilerSummary(data, release) {
  const summary = data.compiler_report?.summary;
  if (!summary || data.provenance?.artifact_sha256 !== release.artifact.sha256) {
    throw new Error('Invalid compiler report or mismatched artifact');
  }
  const perf = summary.performance || summary;
  const memory = summary['DDR access data'] || summary;
  const aggregate = {
    latency_ms: perf['latency (ms)'],
    fps_derived: perf.FPS,
    ddr_mb_per_frame: memory['DDR megabytes per frame'] ?? memory['DDR megabytes per run'],
    bpu_ops_per_frame: summary['BPU OPs per frame (effective)'],
  };
  if (![aggregate.latency_ms, aggregate.fps_derived, aggregate.ddr_mb_per_frame]
    .every(value => Number.isFinite(value) && value > 0)) {
    throw new Error('Incomplete compiler estimates');
  }
  return {
    ...data,
    schema_version: 1,
    target: { platform: release.platform, march: release.artifact.march },
    toolchain: { hbdk: summary['HBDK version'] ?? summary['tool info']?.['hbdk version'] },
    io: { outputs: release.conversion.outputs },
    aggregate,
    subgraphs: [{ name: release.artifact.name, perf: { ...aggregate, fps: perf.FPS } }],
  };
}

// A compiler's automatic policy does not specify which integer widths were used.
// Use the matching report's positive node counts, excluding I/O and accumulators.
export function quantizationLabel(policy, report) {
  if (policy && !/automatic/i.test(policy)) return policy;
  const widths = new Set();
  const counts = report?.quantization?.summary?.dtype_counts ?? {};
  for (const [types, count] of Object.entries(counts)) {
    if (!Number.isInteger(count) || count <= 0) continue;
    for (const type of types.toLowerCase().split(',')) {
      const match = /^(?:si|int)(8|16)$/.exec(type.trim());
      if (match) widths.add(match[1]);
    }
  }
  if (widths.size === 2) return 'INT8/INT16';
  if (widths.size === 1) return 'INT' + [...widths][0];
  return policy ? 'Auto' : null;
}
