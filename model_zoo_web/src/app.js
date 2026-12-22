(() => {
  'use strict';

  const REMOTE_BASE = '';
  const FALLBACK_COVER = 'assets/pending-cover.svg';
  const PLATFORMS = ['S600', 'S100P', 'S100', 'X5'];

  // Clean unified taxonomy fixing all raw slugs from upstream data.js
  const TASK_MAP = {
    '目标检测':     { key: 'detect',     domain: 'vision',     zh: '目标检测',   en: 'Object detection' },
    '旋转框检测':   { key: 'obb',        domain: 'vision',     zh: '旋转框检测', en: 'Oriented detection' },
    '实例分割':     { key: 'seg',        domain: 'vision',     zh: '实例分割',   en: 'Instance segmentation' },
    '手部关键点':   { key: 'hand-landmark', domain: 'vision', zh: '手部关键点', en: 'Hand landmarks' },
    '姿态估计':     { key: 'pose',       domain: 'vision',     zh: '姿态估计',   en: 'Pose estimation' },
    '图像分类':     { key: 'cls',        domain: 'vision',     zh: '图像分类',   en: 'Image classification' },
    '深度估计':     { key: 'depth',      domain: 'vision',     zh: '深度估计',   en: 'Depth estimation' },
    'semseg':       { key: 'semseg',     domain: 'vision',     zh: '语义分割',   en: 'Semantic segmentation' },
    '提示式分割':   { key: 'prompt-seg', domain: 'vision',     zh: '提示式分割', en: 'Promptable segmentation' },
    'track':        { key: 'track',      domain: 'vision',     zh: '目标跟踪',   en: 'Object tracking' },
    '视觉特征提取': { key: 'embed',      domain: 'vision',     zh: '视觉特征提取', en: 'Image embedding' },
    'ocr-det':      { key: 'ocr-det',    domain: 'vision',     zh: '文字检测',   en: 'Text detection' },
    'ocr-rec':      { key: 'ocr-rec',    domain: 'vision',     zh: '文字识别',   en: 'Text recognition' },
    'lpr':          { key: 'lpr',        domain: 'vision',     zh: '车牌识别',   en: 'License plate recognition' },
    '人像抠图':     { key: 'matting',    domain: 'vision',     zh: '人像抠图',   en: 'Portrait matting' },
    '行人重识别':   { key: 'reid',       domain: 'vision',     zh: '行人重识别', en: 'Person Re-ID' },
    'lane':         { key: 'lane',       domain: 'vision',     zh: '车道线检测', en: 'Lane detection' },
    'video-cls':    { key: 'video-cls',  domain: 'vision',     zh: '视频分类',   en: 'Video classification' },
    '文本生成':     { key: 'text-gen',   domain: 'llm',        zh: '文本生成',   en: 'Text generation' },
    '视觉语言模型': { key: 'vlm',        domain: 'multimodal', zh: '视觉语言模型', en: 'Vision-language model' },
    'similarity':   { key: 'similarity', domain: 'multimodal', zh: '图文匹配',   en: 'Image-text similarity' },
    '语音识别':     { key: 'asr',        domain: 'audio',      zh: '语音识别',   en: 'Speech recognition' },
    'asr':          { key: 'asr',        domain: 'audio',      zh: '语音识别',   en: 'Speech recognition' },
  };

  const DOMAINS = [
    { id: 'vision',     zh: '计算机视觉', en: 'Computer Vision', color: '#2563eb' },
    { id: 'llm',        zh: '大语言模型', en: 'LLM',             color: '#7c3aed' },
    { id: 'multimodal', zh: '多模态',     en: 'Multimodal',      color: '#0284c7' },
    { id: 'audio',      zh: '音频',       en: 'Audio',           color: '#0d9488' },
  ];

  const I18N = {
    zh: {
      navCatalog: '模型目录', navReports: '转换报告', fComm: '开发者社区',
      themeDark: '深色', themeLight: '浅色',
      introTitle: '模型目录',
      statFam: '模型家族', statTotal: '模型总量',
      filterBy: '筛选条件', clearAll: '重置',
      onlyVerified: '仅看已实测 / 官方 SDK',
      domainTitle: '任务领域', chipTitle: '目标芯片',
      searchPh: '按模型名、任务、尺寸或芯片搜索',
      sortRec: '默认推荐', sortFast: '延迟最低优先', sortCount: '版本最多优先', sortName: '名称 A–Z',
      countFmt: (n, total) => n === total ? `共 ${total} 个模型家族` : `筛选出 ${n} / ${total} 个模型家族`,
      emptyTitle: '没有找到匹配的模型', emptyDesc: '尝试清空搜索词或放宽左侧筛选条件。',
      pendingText: '已完成转换 · 待板端实测',
      backCatalog: '模型目录', getModel: '获取预编译模型', repo: '模型仓库',
      statusVerified: '板端已实测', statusSdk: '官方 OellmRuntime SDK', statusConv: '已完成 BPU 转换',
      railTitle: '模型变体 / 尺寸',
      stream1: '单路 (1)', stream2: '双路 (2)',
      kpiInf: 'INFERENCE TIME', kpiThru: 'THROUGHPUT', kpiE2e: 'END-TO-END', kpiArtifact: 'ARTIFACT',
      accTitle: 'Accuracy Metrics', accRef: '浮点参考 REFERENCE', accDev: '板端实测 ON-DEVICE',
      viewReport: '查看 OE 转换与逐层量化报告 →',
      noReport: '官方 OellmRuntime 模型包（无 OE 逐层报告）',
      benchNoteBoard: '数据来自板端实机 hrt_model_exec 与 C++ 端到端实测',
      benchNoteSdk: '数据来自 D-Robotics 官方 OellmRuntime SDK 基准测试',
      benchNoteConv: '已完成 BPU 编译转换与主机烟测，板端实测排期中',
      pendingBoxTitle: '已完成 BPU 编译转换与主机验证',
      pendingBoxDesc: '当前可直接下载预编译产物并在板端运行，或点击下方链接查看 OE 编译器估算与逐层量化相似度报告。',
      qsTitle: '快速上手', fullGuide: '仓库源码 ↗', dlStep: '下载预编译模型', runStep: '运行板端推理 / 性能测试',
      copy: '复制', copied: '已复制', propsTitle: '技术规格',
      resTitle: '开发资源', resSample: '示例源码 (GitHub)', resUpstream: '上游开源权重', resOeHtml: '原始 OE HTML 报告',
      resEval: '精度 / 性能评测报告', resDocSample: '示例说明文档', resDocRuntime: '板端运行指南', resDocConv: '模型转换配置',
      resOfficialBench: '官方 SDK 基准文档', licTitle: '模型许可',
      dlgKicker: '获取预编译模型', dlgChip: '1. 选择目标芯片', dlgSize: '2. 选择模型变体',
      dlgVars: n => `${n} 个变体`, dlgLat: '延迟', dlgFileSz: '文件大小', dlgArt: '当前选中产物', dlgBtn: '下载模型',
      repTitle: 'OE 转换与量化报告', repBack: '返回模型详情', repOpenHtml: '打开原始 HTML ↗',
      repOverview: '概览', repQuant: '逐层量化', repRaw: '原始 JSON',
      repLoading: '正在加载 OE 转换与量化报告…',
      repError: '未能加载在线 JSON 报告（可能受网络环境影响），可直接打开原始 HTML 报告。',
      repSearch: '搜索算子节点名或类型…', unitAll: '执行单元：全部', opAll: '算子类型：全部',
      repShowing: (n, tot) => `显示 ${n} / ${tot} 个量化节点`,
      repCompEst: '编译器估算 (Subgraphs)', repBoardMsr: '板端实测拆解',
      repInputs: '模型输入 Tensor', repOutputs: '模型输出 Tensor', repToolchain: 'OE 工具链与目标架构',
      repOutCmp: '输出级量化误差对比',
      toastCopied: '已复制到剪贴板',
      preLbl: '前处理 Preprocess', runLbl: 'BPU Runtime', postLbl: '后处理 Postprocess',
    },
    en: {
      navCatalog: 'Models', navReports: 'Reports', fComm: 'Community',
      themeDark: 'Dark', themeLight: 'Light',
      introTitle: 'Models',
      statFam: 'Families', statTotal: 'Total Models',
      filterBy: 'Filter by', clearAll: 'Clear all',
      onlyVerified: 'Verified / Official SDK only',
      domainTitle: 'Domain / Use Case', chipTitle: 'Chipset',
      searchPh: 'Search by model name, task, size, or chipset',
      sortRec: 'Recommended', sortFast: 'Lowest latency', sortCount: 'Most variants', sortName: 'Name A–Z',
      countFmt: (n, total) => n === total ? `${total} model families` : `${n} of ${total} model families`,
      emptyTitle: 'No matching models', emptyDesc: 'Try clearing your search query or adjusting the filters.',
      pendingText: 'Converted · Benchmark pending',
      backCatalog: 'Models', getModel: 'Get precompiled model', repo: 'Repository',
      statusVerified: 'Board verified', statusSdk: 'Official OellmRuntime SDK', statusConv: 'BPU converted',
      railTitle: 'Variant / Size',
      stream1: '1 stream', stream2: '2 streams',
      kpiInf: 'INFERENCE TIME', kpiThru: 'THROUGHPUT', kpiE2e: 'END-TO-END', kpiArtifact: 'ARTIFACT',
      accTitle: 'Accuracy Metrics', accRef: 'FLOAT REFERENCE', accDev: 'ON-DEVICE',
      viewReport: 'View OE conversion & layer-wise report →',
      noReport: 'Official OellmRuntime package (no OE layer report)',
      benchNoteBoard: 'Measured on-board via hrt_model_exec & native C++ pipeline',
      benchNoteSdk: 'Published by D-Robotics OellmRuntime SDK benchmark suite',
      benchNoteConv: 'BPU conversion & host smoke passed · on-board benchmark queued',
      pendingBoxTitle: 'BPU conversion & host validation passed',
      pendingBoxDesc: 'Precompiled artifact is ready to download and run. Inspect the live OE report below for compiler latency and cosine similarity.',
      qsTitle: 'Quick start', fullGuide: 'Sample repo ↗', dlStep: 'Download precompiled model', runStep: 'Run on-board inference / benchmark',
      copy: 'Copy', copied: 'Copied', propsTitle: 'Technical Details',
      resTitle: 'Resources', resSample: 'Sample source (GitHub)', resUpstream: 'Upstream weights', resOeHtml: 'Original OE HTML report',
      resEval: 'Evaluation report', resDocSample: 'Sample docs', resDocRuntime: 'Runtime guide', resDocConv: 'Conversion config',
      resOfficialBench: 'Official SDK benchmark', licTitle: 'License',
      dlgKicker: 'Precompiled Artifact', dlgChip: '1. Select chipset', dlgSize: '2. Select variant',
      dlgVars: n => `${n} variants`, dlgLat: 'Latency', dlgFileSz: 'Size', dlgArt: 'Selected artifact', dlgBtn: 'Download',
      repTitle: 'OE Conversion & Quantization Report', repBack: 'Back to model', repOpenHtml: 'Open original HTML ↗',
      repOverview: 'Overview', repQuant: 'Layer-wise quantization', repRaw: 'Raw JSON',
      repLoading: 'Loading OE conversion & quantization report…',
      repError: 'Could not load remote JSON report. Open the original HTML report directly.',
      repSearch: 'Search node name or op type…', unitAll: 'Execution unit: All', opAll: 'Op type: All',
      repShowing: (n, tot) => `Showing ${n} of ${tot} quantized nodes`,
      repCompEst: 'Compiler Estimate (Subgraphs)', repBoardMsr: 'On-Board Breakdown',
      repInputs: 'Model Inputs', repOutputs: 'Model Outputs', repToolchain: 'OE Toolchain & Target',
      repOutCmp: 'Output-Level Quantization Comparison',
      toastCopied: 'Copied to clipboard',
      preLbl: 'Preprocess', runLbl: 'BPU Runtime', postLbl: 'Postprocess',
    }
  };

  // State
  const savedTheme = (() => { try { return localStorage.getItem('rdk-mz-routea-theme'); } catch { return null; } })();
  const state = {
    theme: savedTheme || 'light',
    lang: 'zh',
    view: 'catalog', // catalog | detail | reports
    q: '',
    domain: null,
    task: null,
    chips: new Set(),
    onlyVerified: false,
    sort: 'rec',
    // detail
    catalogId: null,
    variantName: null,
    chip: 'S600',
    conc: 1,
    accIdx: 0,
    popover: null,
    // reports
    repAssetId: null,
    repTab: 'overview', // overview | quant | raw
    repQ: '',
    repUnit: '',
    repOp: '',
    repLimit: 120,
    // dialog
    dlChip: 'S600',
    dlVariantName: null,
  };

  let RAW_DATA = null;
  let FAMILIES = [];
  let FAM_BY_ID = new Map();
  let ASSET_BY_ID = new Map();
  let REPORT_ASSETS = [];
  const REPORT_CACHE = new Map();

  const t = k => I18N[state.lang][k];
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  function svg(name) {
    const map = {
      search: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>',
      chev: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>',
      bolt: '<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/></svg>',
      check: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
      x: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>',
      moon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>',
      sun: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>',
      dl: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>',
      ext: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 3h6v6"/><path d="M10 14 21 3"/><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/></svg>',
      copy: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="14" height="14" x="8" y="8" rx="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>',
      help: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3"/><path d="M12 17h.01"/></svg>',
    };
    return map[name] || '';
  }

  function fmtBytes(b) {
    if (!b || !Number.isFinite(b)) return '—';
    if (b >= 1024 ** 3) return (b / 1024 ** 3).toFixed(2) + ' GiB';
    if (b >= 1024 ** 2) return (b / 1024 ** 2).toFixed(b >= 100 * 1024 ** 2 ? 1 : 2) + ' MiB';
    return Math.round(b / 1024) + ' KiB';
  }

  function fmtNum(v, d = 2) {
    if (v == null || !Number.isFinite(Number(v))) return '—';
    return Number(Number(v).toFixed(d)).toLocaleString(undefined, { maximumFractionDigits: d });
  }

  function inferOrg(m) {
    const cid = (m.catalogId || '').toLowerCase();
    const src = (m.upstreamModelUrl || '').toLowerCase();
    if (cid.startsWith('ultralytics') || cid.startsWith('yolov5')) return 'Ultralytics';
    if (cid.startsWith('yoloe')) return 'THU-MIG · YOLOE';
    if (cid.startsWith('gemma')) return 'Google · OellmRuntime';
    if (cid.startsWith('qwen')) return 'Alibaba Qwen · OellmRuntime';
    if (cid.startsWith('microsoft/phi')) return 'Microsoft · OellmRuntime';
    if (cid.startsWith('opengvlab')) return 'OpenGVLab · OellmRuntime';
    if (cid.startsWith('openai/whisper')) return 'OpenAI · OellmRuntime';
    if (cid.startsWith('meta') || cid.includes('dinov2') || cid.includes('convnext') || cid.includes('sam')) return 'Meta AI';
    if (cid.includes('mobilenet') || cid.includes('efficientnet') || cid.includes('siglip') || cid.includes('vit/') || cid.includes('googlenet')) return 'Google Research';
    if (cid.includes('depth_anything')) return 'DepthAnything';
    if (cid.includes('resnet') || cid.includes('resnext') || cid.includes('fasterrcnn') || cid.includes('fcos') || cid.includes('3dresnet')) return 'TorchVision';
    if (cid.includes('clip')) return 'OpenAI';
    if (cid.includes('fastvit') || cid.includes('mobileone')) return 'Apple ML';
    if (cid.includes('paddle') || cid.includes('hgnet') || cid.includes('ppocr')) return 'PaddlePaddle';
    if (cid.includes('bytetrack')) return 'ByteDance';
    if (cid.includes('repvgg') || cid.includes('repvit') || cid.includes('repghost')) return 'timm · RepSeries';
    if (cid.includes('asr/asr')) return 'Meta · Wav2Vec2';
    if (src.includes('huggingface.co/')) {
      const org = src.split('huggingface.co/')[1].split('/')[0];
      if (org) return org;
    }
    return 'D-Robotics Model Zoo';
  }

  function railLabel(variantName, famName) {
    let s = String(variantName || '').trim();
    const f = String(famName || '').trim();
    if (f && s.toLowerCase().startsWith(f.toLowerCase() + ' ')) {
      s = s.slice(f.length + 1).trim();
    } else if (f && s.toLowerCase().startsWith(f.toLowerCase() + '-')) {
      const rest = s.slice(f.length + 1).trim();
      if (rest.length >= 3) s = rest;
    } else if (f.includes(' ')) {
      const suffix = f.split(' ').slice(1).join(' ');
      if (suffix && s.toLowerCase().endsWith(' ' + suffix.toLowerCase())) {
        s = s.slice(0, -(suffix.length + 1)).trim();
      }
    }
    return s || variantName;
  }

  function shortSizeLabel(asset, famName) {
    if (asset.releaseStatus === 'official') {
      let s = asset.variantName || asset.modelSize || '';
      if (famName && s.toLowerCase().startsWith(famName.toLowerCase())) {
        s = s.slice(famName.length).replace(/^[-\s]+/, '').trim();
      }
      return s || asset.modelSize || asset.variantName;
    }
    let key = asset.variantKey || asset.modelSize || asset.variantName || '';
    // strip long date/compile suffixes like small-518x686-int16-20261103-o1
    key = key.replace(/-202\d{5}.*$/i, '').replace(/-int(8|16).*$/i, '');
    if (key.length > 16) key = key.slice(0, 15) + '…';
    return key || asset.variantName;
  }

  function getLatency1(asset) {
    const perf = asset.benchmark?.performance || [];
    const lat = perf.find(p => p.metric === 'latency' && (p.concurrency || 1) === 1)
      || perf.find(p => p.metric === 'latency');
    return lat ? Number(lat.value) : null;
  }

  function getPrecisionLabel(asset) {
    const raw = String(
      asset.precisionPolicy || asset.benchmark?.precision || asset.benchmark?.precisionPolicy || ''
    ).toLowerCase();
    const fn = String(asset.assets?.[0]?.filename || '').toLowerCase();
    if (/\bw4\b/.test(raw)) return 'W4';
    if (/\bw8\b/.test(raw)) return 'W8';
    if (raw.includes('fp16')) return 'FP16';
    if (raw.includes('int8') && raw.includes('int16')) return 'INT8/16';
    if (raw.includes('int16')) return 'INT16';
    if (raw.includes('int8')) return 'INT8';
    if (raw.includes('automatic') || raw.includes('mixed')) return 'INT8/16';
    if (fn.includes('int16')) return 'INT16';
    if (fn.includes('int8')) return 'INT8';
    return 'INT8';
  }

  function buildCatalog(data) {
    RAW_DATA = data;
    ASSET_BY_ID.clear();
    FAM_BY_ID.clear();
    REPORT_ASSETS = [];

    const groups = new Map();
    for (const a of data.models || []) {
      ASSET_BY_ID.set(a.id, a);
      if (a.reportDataUrl) REPORT_ASSETS.push(a);
      const cid = a.catalogId;
      if (!groups.has(cid)) groups.set(cid, []);
      groups.get(cid).push(a);
    }

    const families = [];
    for (const [cid, items] of groups.entries()) {
      const sample = items[0];
      const taskInfo = TASK_MAP[sample.task] || TASK_MAP[sample.taskId] || {
        key: sample.taskId || sample.task,
        domain: 'vision',
        zh: sample.task || sample.taskId,
        en: sample.taskId || sample.task,
      };
      const domObj = DOMAINS.find(d => d.id === taskInfo.domain) || DOMAINS[0];

      // Platforms sorted in flagship order
      const platSet = new Set(items.map(x => x.releasePlatform));
      const platforms = PLATFORMS.filter(p => platSet.has(p));

      // Group unique variants while preserving data.js natural size order
      const variantOrder = [];
      const variantMap = new Map(); // variantName -> { name, shortLabel, byChip: Map<chip, asset> }
      for (const a of items) {
        if (!variantMap.has(a.variantName)) {
          const v = { name: a.variantName, shortLabel: shortSizeLabel(a, sample.name), byChip: new Map() };
          variantMap.set(a.variantName, v);
          variantOrder.push(v);
        }
        variantMap.get(a.variantName).byChip.set(a.releasePlatform, a);
      }

      // Status summary
      const hasOfficial = items.some(x => x.releaseStatus === 'official');
      const hasReleased = items.some(x => x.releaseStatus === 'released');
      const status = hasOfficial ? 'official' : hasReleased ? 'released' : 'converted';

      // Best headline metric (prefer S600 then S100P then S100 then X5)
      let headline = null;
      let headlineChip = null;
      let sortMs = 999999;

      if (hasOfficial) {
        // Pick fastest decode or lowest rtf / ttft
        let best = null;
        for (const a of items) {
          const m = a.officialBenchmark?.metrics;
          if (!m) continue;
          if (m.rtf != null) {
            if (!best || m.rtf < best.val) best = { text: `${m.rtf} RTF`, chip: a.releasePlatform, val: m.rtf, sort: m.ttft_ms || 30 };
          } else if (m.decode_tokens_per_second != null) {
            if (!best || m.decode_tokens_per_second > best.val) best = { text: `${m.decode_tokens_per_second} tok/s`, chip: a.releasePlatform, val: m.decode_tokens_per_second, sort: 1000 / Math.max(1, m.decode_tokens_per_second) };
          } else if (Array.isArray(m.decode_tokens_per_second_range)) {
            const hi = m.decode_tokens_per_second_range[1];
            if (!best || hi > best.val) best = { text: `${m.decode_tokens_per_second_range[0]}–${hi} tok/s`, chip: a.releasePlatform, val: hi, sort: 1000 / Math.max(1, hi) };
          }
        }
        if (best) { headline = best.text; headlineChip = best.chip; sortMs = best.sort; }
      } else {
        for (const p of PLATFORMS) {
          let bestLat = null;
          for (const a of items) {
            if (a.releasePlatform !== p) continue;
            const l = getLatency1(a);
            if (l != null && (bestLat == null || l < bestLat)) bestLat = l;
          }
          if (bestLat != null) {
            headline = `${bestLat.toFixed(2)} ms`;
            headlineChip = p;
            sortMs = bestLat;
            break;
          }
        }
      }

      // Precision summary
      const precs = [...new Set(items.map(getPrecisionLabel))];
      const quantSummary = (precs.includes('INT8/16') && precs.every(p => p.startsWith('INT')))
        ? 'INT8/16'
        : precs.slice(0, 2).join(' / ');

      // Real visual cover only if NOT synthetic '任务示意图'
      const hasRealCover = Boolean(sample.coverImage && sample.coverLabel && sample.coverLabel !== '任务示意图');

      // Priority weight for recommended sort (flagship verified & official SDK first)
      let recScore = 0;
      if (cid.includes('yolo11/detect')) recScore = 1000;
      else if (cid.includes('yolo26/detect')) recScore = 990;
      else if (cid.includes('gemma4')) recScore = 980;
      else if (cid.includes('qwen3-5')) recScore = 970;
      else if (cid.includes('yolo11/seg')) recScore = 960;
      else if (cid.includes('yolo11/pose')) recScore = 950;
      else if (cid.includes('qwen3/text-gen')) recScore = 940;
      else if (cid.includes('qwen3-vl')) recScore = 930;
      else if (cid.includes('whisper')) recScore = 920;
      else if (cid.includes('yolo26/')) recScore = 880;
      else if (cid.includes('mobilenetv4')) recScore = 870;
      else if (cid.includes('resnet/resnet')) recScore = 860;
      else if (status === 'official') recScore = 820;
      else if (status === 'released') recScore = 600 + platforms.length * 25 + Math.min(20, variantOrder.length * 2);
      else recScore = 200 + platforms.length * 10;

      const fam = {
        id: cid,
        name: sample.name,
        org: inferOrg(sample),
        dotColor: domObj.color,
        domain: taskInfo.domain,
        taskKey: taskInfo.key,
        taskZh: taskInfo.zh,
        taskEn: taskInfo.en,
        descZh: sample.description || '',
        descEn: sample.descriptionEn || sample.description || '',
        status,
        platforms,
        variants: variantOrder,
        assets: items,
        headline,
        headlineChip,
        sortMs,
        quantSummary: sample.dataPending ? 'Preview' : quantSummary,
        recScore,
        cardCover: sample.coverImage ? REMOTE_BASE + sample.coverImage : null,
        coverImage: hasRealCover ? REMOTE_BASE + sample.coverImage : null,
        coverLabel: sample.coverLabel || '',
      };
      families.push(fam);
      FAM_BY_ID.set(cid, fam);
    }

    families.sort((a, b) => b.recScore - a.recScore || a.name.localeCompare(b.name));
    FAMILIES = families;

    // Sort report assets for picker: YOLO11n S600 first, then flagship verified
    REPORT_ASSETS.sort((a, b) => {
      const fa = FAM_BY_ID.get(a.catalogId)?.recScore || 0;
      const fb = FAM_BY_ID.get(b.catalogId)?.recScore || 0;
      if (fb !== fa) return fb - fa;
      const pa = PLATFORMS.indexOf(a.releasePlatform);
      const pb = PLATFORMS.indexOf(b.releasePlatform);
      return pa - pb || a.variantName.localeCompare(b.variantName);
    });
  }

  function customSelect(id, opts, val, extraClass = '') {
    const cur = opts.find(o => o.value === val) || opts[0];
    return `<div class="ui-select ${extraClass}" data-sel="${id}">
      <button type="button" class="ui-select-trigger" aria-expanded="false">
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(cur?.label || '')}</span>${svg('chev')}
      </button>
      <ul class="ui-select-menu" role="listbox" hidden>
        ${opts.map(o => `<li role="option" data-val="${esc(o.value)}" aria-selected="${o.value === cur?.value}"><span>${esc(o.label)}</span>${o.value === cur?.value ? svg('check') : ''}</li>`).join('')}
      </ul>
    </div>`;
  }

  function getDomainTasks(domainId) {
    const map = new Map();
    for (const f of FAMILIES) {
      if (f.domain !== domainId) continue;
      if (!map.has(f.taskKey)) map.set(f.taskKey, { key: f.taskKey, zh: f.taskZh, en: f.taskEn, count: 0 });
      map.get(f.taskKey).count++;
    }
    return [...map.values()].sort((a, b) => b.count - a.count || a.zh.localeCompare(b.zh));
  }

  /* ========================================================================
     VIEW 1: Catalog (Pure-Data Cards · Route A)
     ======================================================================== */
  function renderCatalog() {
    let list = FAMILIES.filter(f => {
      if (state.onlyVerified && f.status === 'converted') return false;
      if (state.domain && f.domain !== state.domain) return false;
      if (state.task && f.taskKey !== state.task) return false;
      if (state.chips.size && !f.platforms.some(p => state.chips.has(p))) return false;
      if (state.q) {
        const hay = `${f.name} ${f.org} ${f.id} ${f.taskZh} ${f.taskEn} ${f.descZh} ${f.descEn} ${f.platforms.join(' ')} ${f.variants.map(v => v.name).join(' ')}`.toLowerCase();
        return state.q.toLowerCase().split(/\s+/).every(w => hay.includes(w));
      }
      return true;
    });

    if (state.sort === 'fast') list = [...list].sort((a, b) => a.sortMs - b.sortMs || b.recScore - a.recScore);
    else if (state.sort === 'count') list = [...list].sort((a, b) => b.variants.length - a.variants.length || b.recScore - a.recScore);
    else if (state.sort === 'name') list = [...list].sort((a, b) => a.name.localeCompare(b.name));

    const summary = RAW_DATA.catalog?.summary || {};
    const hasFilter = Boolean(state.q || state.domain || state.task || state.chips.size || state.onlyVerified);

    const activeTags = [];
    if (state.onlyVerified) activeTags.push({ label: t('onlyVerified'), k: 'verified' });
    if (state.domain) {
      const d = DOMAINS.find(x => x.id === state.domain);
      activeTags.push({ label: state.lang === 'zh' ? d.zh : d.en, k: 'domain' });
    }
    if (state.task) {
      const tk = FAMILIES.find(f => f.taskKey === state.task);
      if (tk) activeTags.push({ label: state.lang === 'zh' ? tk.taskZh : tk.taskEn, k: 'task' });
    }
    state.chips.forEach(c => activeTags.push({ label: `RDK ${c}`, k: `chip:${c}` }));

    return `
      <section class="catalog-intro">
        <h1>${t('introTitle')}</h1>
        <div class="intro-stats">
          <div><b>${FAMILIES.length}</b>${t('statFam')}</div>
          <div><b>${summary.asset_count || RAW_DATA.models.length}</b>${t('statTotal')}</div>
        </div>
      </section>

      <div class="catalog-layout">
        <aside class="filter-card">
          <div class="filter-hd">
            <h2>${t('filterBy')}</h2>
            <button type="button" class="filter-reset" id="reset-all" ${hasFilter ? '' : 'disabled'}>${t('clearAll')}</button>
          </div>

          <div class="filter-sec">
            <button type="button" class="toggle-row" id="toggle-verified" aria-pressed="${state.onlyVerified}">
              <span>${t('onlyVerified')}</span>
              <span class="switch"></span>
            </button>
          </div>

          <div class="filter-sec">
            <div class="filter-sec-title">${t('domainTitle')}</div>
            ${DOMAINS.map(d => {
              const cnt = FAMILIES.filter(f => f.domain === d.id).length;
              const open = state.domain === d.id;
              const subTasks = getDomainTasks(d.id);
              return `<div>
                <button type="button" class="domain-btn" data-dom="${d.id}" aria-pressed="${open && !state.task}">
                  <span>${state.lang === 'zh' ? d.zh : d.en}</span>
                  <span class="cnt">${cnt}</span>
                </button>
                ${open && subTasks.length > 1 ? `<div class="sub-tasks">
                  ${subTasks.map(tk => `<button type="button" class="domain-btn" data-task="${tk.key}" data-parent="${d.id}" aria-pressed="${state.task === tk.key}">
                    <span>${state.lang === 'zh' ? tk.zh : tk.en}</span>
                    <span class="cnt">${tk.count}</span>
                  </button>`).join('')}
                </div>` : ''}
              </div>`;
            }).join('')}
          </div>

          <div class="filter-sec">
            <div class="filter-sec-title">${t('chipTitle')}</div>
            ${PLATFORMS.map(p => `<label class="check-row">
              <input type="checkbox" data-chip-chk="${p}" ${state.chips.has(p) ? 'checked' : ''}>
              <span>RDK ${p}</span>
              <span class="cnt">${FAMILIES.filter(f => f.platforms.includes(p)).length}</span>
            </label>`).join('')}
          </div>
        </aside>

        <section style="min-width:0;">
          <div class="main-toolbar">
            <label class="search-bar">
              ${svg('search')}
              <input id="cat-q" value="${esc(state.q)}" placeholder="${t('searchPh')}">
              ${state.q ? `<button type="button" class="search-clear" id="clear-q" aria-label="Clear">${svg('x')}</button>` : '<kbd class="search-kbd">/</kbd>'}
            </label>
            ${customSelect('sort', [
              { value: 'rec', label: t('sortRec') },
              { value: 'fast', label: t('sortFast') },
              { value: 'count', label: t('sortCount') },
              { value: 'name', label: t('sortName') },
            ], state.sort)}
          </div>

          <div class="meta-row">
            <span class="meta-count tnum">${t('countFmt')(list.length, FAMILIES.length)}</span>
            ${activeTags.length ? `<div class="active-chips">${activeTags.map(a => `<span class="active-chip">${esc(a.label)}<button type="button" data-rm="${esc(a.k)}">${svg('x')}</button></span>`).join('')}</div>` : ''}
          </div>

          ${list.length ? `<div class="data-grid">
            ${list.map(f => {
              const maxPills = f.variants.some(v => v.shortLabel.length > 5) ? 2 : 5;
              const shownVars = f.variants.slice(0, maxPills);
              const extra = f.variants.length - shownVars.length;
              return `<article class="data-card" data-open="${esc(f.id)}" tabindex="0">
                <div class="dc-media">
                  ${f.cardCover ? `<img src="${esc(f.cardCover)}" alt="${esc(f.name)}" loading="lazy" onerror="this.onerror=null;this.src='assets/pending-cover.svg'">` : ''}
                </div>
                <div class="dc-body">
                  <div class="dc-top">
                    <h3 class="dc-title" title="${esc(f.name)}">${esc(f.name)}</h3>
                    ${f.headline
                      ? `<span class="dc-latency">${svg('bolt')}${esc(f.headline)} <span>· ${f.headlineChip}</span></span>`
                      : `<span class="dc-latency is-pending">${f.assets[0].dataPending ? (state.lang === 'zh' ? '待补充' : 'In review') : state.lang === 'zh' ? '待实测' : 'Pending'}</span>`}
                  </div>
                  <p class="dc-desc">${esc(state.lang === 'zh' ? f.descZh : f.descEn)}</p>
                  <div class="dc-pills">
                    <span class="pill-task">${esc(state.lang === 'zh' ? f.taskZh : f.taskEn)}</span>
                    ${shownVars.map(v => `<span class="pill-size">${esc(v.shortLabel)}</span>`).join('')}
                    ${extra > 0 ? `<span class="pill-more">+${extra}</span>` : ''}
                  </div>
                  <div class="dc-foot">
                    <div class="chip-row">${f.platforms.map(p => `<span class="hw-chip">${p}</span>`).join('')}</div>
                    <span>${esc(f.quantSummary)}</span>
                  </div>
                </div>
              </article>`;
            }).join('')}
          </div>` : `<div class="empty-state">
            <h3>${t('emptyTitle')}</h3>
            <p>${t('emptyDesc')}</p>
            <button type="button" class="btn btn-secondary btn-sm" id="empty-reset" style="margin-top:14px;">${t('clearAll')}</button>
          </div>`}
        </section>
      </div>`;
  }

  /* ========================================================================
     VIEW 2: Model Detail (Conditional Visual Hero + 3-Col Instrument Panel)
     ======================================================================== */
  function resolveDetailSelection() {
    const fam = FAM_BY_ID.get(state.catalogId) || FAMILIES[0];
    state.catalogId = fam.id;

    let variant = fam.variants.find(v => v.name === state.variantName) || fam.variants[0];
    state.variantName = variant.name;

    if (!variant.byChip.has(state.chip)) {
      state.chip = PLATFORMS.find(p => variant.byChip.has(p)) || [...variant.byChip.keys()][0];
    }
    const asset = variant.byChip.get(state.chip);
    return { fam, variant, asset };
  }

  function buildQuickStartSteps(asset) {
    if (Array.isArray(asset.quickStart) && asset.quickStart.length) {
      return asset.quickStart.map(s => ({ title: s.title, cmd: s.command }));
    }
    const primary = asset.assets?.[0];
    const steps = [];
    if (primary) {
      steps.push({
        title: t('dlStep'),
        cmd: `wget -O ${primary.filename} \\\n  ${primary.url}`,
      });
    }
    if (asset.runtimeCommand) {
      steps.push({ title: t('runStep'), cmd: asset.runtimeCommand });
    } else if (primary) {
      steps.push({
        title: t('runStep'),
        cmd: `hrt_model_exec perf --model_file ${primary.filename} \\\n  --frame_count 200 --thread_num 1`,
      });
    }
    return steps;
  }

  function renderPendingReview(fam, asset) {
    const en = state.lang === 'en';
    const review = asset.localReview;
    const link = (url, label) => `<a class="btn btn-secondary" href="${esc(url)}" target="_blank" rel="noopener">${esc(label)} ↗</a>`;
    const files = asset.documentedDownloads || [];
    const chips = fam.platforms.map(p => `<button type="button" class="${p === state.chip ? 'is-on' : ''}" data-dchip="${p}">RDK ${p}</button>`);
    const rows = files.map(file => {
      const graph = review?.graphs.find(item => item.url === file.url);
      return `<section class="box-sec">
        <div class="box-sec-hd"><h2>${esc(file.filename.split('/').pop())}</h2></div>
        ${graph ? `<p>${esc(graph.parameters.toLocaleString())} ${en ? 'parameters' : '参数'} · ${graph.conv_gflops.toFixed(3)} GFLOPs · ${fmtBytes(graph.size_bytes)}</p>` : ''}
        <div class="hero-actions">${link(file.url, t('getModel'))}
        ${graph ? link(graph.report, en ? 'OE report' : '转换报告') + link(graph.checksums, 'SHA-256') : ''}</div>
      </section>`;
    });
    const metrics = review?.cpp.map(run => `<div class="inst-kpi">
      <div class="inst-kpi-lbl">${run.streams} ${en ? '× C++ stream' : '路 C++'}</div>
      <strong>${run.total.mean.toFixed(2)}</strong> ms
      <small>P95 · ${run.total.p95.toFixed(2)} ms</small>
    </div><div class="inst-kpi">
      <div class="inst-kpi-lbl">${run.streams} ${en ? '× throughput' : '路总吞吐'}</div>
      <strong>${run.fps.toFixed(2)}</strong> FPS
      <small>${run.frames} ${en ? 'frames' : '帧'}</small>
    </div>`).join('');
    return `<div class="detail-shell review-shell">
      <nav class="breadcrumb"><button type="button" data-nav="catalog">← ${t('backCatalog')}</button>
        <span>/</span>${en ? 'Local review' : '本地预览'}</nav>
      <section class="detail-hero ${review ? '' : 'is-text-only'}">
        <div><span class="pill-task">${esc(en ? fam.taskEn : fam.taskZh)}</span>
          <h1>${esc(fam.name)}</h1><p class="lead">${esc(en ? fam.descEn : fam.descZh)}</p>
          <div class="inst-chips">${chips.join('')}</div>
          ${review ? `<div class="hero-actions">${link('hand-landmark.html?target=' + state.chip.toLowerCase() + '&lang=' + state.lang, en ? 'View landmarks' : '查看关键点')}${link(review.board, en ? 'Board receipt' : '板测记录')}</div>` : ''}
        </div>
        ${review ? `<div class="hero-media"><img src="${esc(asset.coverImage)}" alt="${esc(fam.name)}"></div>` : ''}
      </section>
      ${review ? `<section class="box-sec"><h2>${en ? 'Two hands · predecoded input' : '双手端到端 · 已解码输入'}</h2>
        <div class="inst-kpi-box">${metrics}</div>
        <p>${en ? 'PCK@0.2, AUC and EPE were checked on three fixtures only. Full evaluation pending.' : 'PCK@0.2、AUC 和 EPE 仅在 3 张回归图上核验。完整数据集精度待补。'}</p></section>` : ''}
      ${rows.join('')}
      ${asset.quickstart?.download ? `<section class="box-sec"><h2>${t('qsTitle')}</h2>
        <p>${en ? 'From the sample repository root, set O to an external output directory.' : '在示例仓库根目录执行，先将 O 设置为仓库外的输出目录。'}</p>
        <div class="code-card"><pre><code>${esc(asset.quickstart.download)}</code></pre></div></section>` : ''}
    </div>`;
  }

  function renderDetail() {
    const { fam, variant, asset } = resolveDetailSelection();
    if (RAW_DATA.catalog?.status === 'pending-review' && asset.dataPending) {
      return renderPendingReview(fam, asset);
    }
    const primaryFile = asset.assets?.[0];
    const isOfficial = asset.releaseStatus === 'official';
    const isReleased = asset.releaseStatus === 'released';
    const perfList = asset.benchmark?.performance || [];
    const e2eList = asset.benchmark?.endToEnd || [];
    const accList = asset.benchmark?.accuracy || [];

    const availConcs = [...new Set(perfList.map(p => p.concurrency || 1))].sort((a, b) => a - b);
    if (availConcs.length && !availConcs.includes(state.conc)) state.conc = availConcs[0];

    let kpiHTML = '';
    let accHTML = '';
    let benchNote = t('benchNoteBoard');

    if (isOfficial) {
      benchNote = t('benchNoteSdk');
      const m = asset.officialBenchmark?.metrics || {};
      const src = asset.officialBenchmark?.source || {};
      const decodeText = m.decode_tokens_per_second != null
        ? fmtNum(m.decode_tokens_per_second, 1)
        : Array.isArray(m.decode_tokens_per_second_range)
          ? `${m.decode_tokens_per_second_range[0]}–${m.decode_tokens_per_second_range[1]}`
          : '—';
      const fourthLbl = m.rtf != null ? 'REAL-TIME FACTOR' : m.vision_ms != null ? 'VISION ENCODE' : m.max_speedup != null ? 'MAX SPEEDUP' : 'CONTEXT';
      const fourthVal = m.rtf != null ? `${m.rtf}` : m.vision_ms != null ? `${m.vision_ms} ms` : m.max_speedup != null ? `${m.max_speedup}×` : src.context_length ? `${src.context_length}` : 'Standard';
      const fourthSub = m.rtf != null ? `${(1 / Math.max(0.001, m.rtf)).toFixed(0)}× real-time` : m.vision_ms != null ? 'Image encoder' : m.max_speedup != null ? 'Speculative' : 'tokens';

      kpiHTML = `<div class="inst-kpi-box">
        <div class="inst-kpi"><div class="inst-kpi-lbl">TTFT</div><strong>${m.ttft_ms != null ? fmtNum(m.ttft_ms, 0) : '—'}</strong><small>ms</small></div>
        <div class="inst-kpi"><div class="inst-kpi-lbl">DECODE</div><strong>${decodeText}</strong><small>tok / s</small></div>
        <div class="inst-kpi"><div class="inst-kpi-lbl">MEMORY</div><strong>${m.memory_gb != null ? m.memory_gb + ' GB' : '—'}</strong><small>Linux + ION</small></div>
        <div class="inst-kpi"><div class="inst-kpi-lbl">${fourthLbl}</div><strong>${fourthVal}</strong><small>${fourthSub}</small></div>
      </div>`;

      accHTML = `<div class="inst-acc-hd"><h3>OellmRuntime</h3></div>
        <div class="acc-tile"><span>PRECISION</span><strong>${esc(getPrecisionLabel(asset))}</strong><small>SDK v${esc(src.sdk_version || '2.0.0')}</small></div>
        <div class="acc-tile"><span>PACKAGE SIZE</span><strong class="is-accent">${primaryFile ? fmtBytes(primaryFile.sizeBytes) : '—'}</strong><small>${esc((primaryFile?.format || 'zip').toUpperCase())}</small></div>`;
    } else if (isReleased && perfList.length) {
      const latObj = perfList.find(p => p.metric === 'latency' && (p.concurrency || 1) === state.conc)
        || perfList.find(p => p.metric === 'latency');
      const thruObj = perfList.find(p => p.metric === 'throughput' && (p.concurrency || 1) === state.conc)
        || perfList.find(p => p.metric === 'throughput');
      const e2eObj = e2eList.find(e => (e.timing?.pipelineStreams || 1) === state.conc) || e2eList[0];
      const em = e2eObj?.metrics || null;

      kpiHTML = `<div class="inst-kpi-box">
        <div class="inst-kpi">
          <div class="inst-kpi-lbl">${t('kpiInf')}</div>
          <strong>${latObj ? Number(latObj.value).toFixed(2) : '—'}</strong>
          <small>${latObj?.observedMin != null ? `ms (${Number(latObj.observedMin).toFixed(2)}–${Number(latObj.observedMax).toFixed(2)})` : 'ms'}</small>
        </div>
        <div class="inst-kpi">
          <div class="inst-kpi-lbl">${t('kpiThru')}</div>
          <strong>${thruObj ? Math.round(thruObj.value).toLocaleString() : '—'}</strong>
          <small>inferences / s</small>
        </div>
        <div class="inst-kpi">
          <div class="inst-kpi-lbl">${t('kpiE2e')} ${em ? `<button type="button" class="info-btn" data-pop="e2e" aria-label="Breakdown">${svg('help')}</button>` : ''}</div>
          <strong>${em?.endToEnd ? Number(em.endToEnd.value).toFixed(2) : '—'}</strong>
          <small>${e2eObj ? `ms (${Math.round(e2eObj.throughputFps)} FPS)` : 'C++ pipeline'}</small>
          ${state.popover === 'e2e' && em ? `<div class="popover">
            <div class="pop-row"><span>${t('preLbl')}</span><b>${Number(em.preprocess?.value || 0).toFixed(2)} ms</b></div>
            <div class="pop-row"><span>${t('runLbl')}</span><b>${Number(em.runtime?.value || 0).toFixed(2)} ms</b></div>
            <div class="pop-row"><span>${t('postLbl')}</span><b>${Number(em.postprocess?.value || 0).toFixed(2)} ms</b></div>
          </div>` : ''}
        </div>
        <div class="inst-kpi">
          <div class="inst-kpi-lbl">${t('kpiArtifact')}</div>
          <strong>${primaryFile ? fmtBytes(primaryFile.sizeBytes) : '—'}</strong>
          <small>${esc(getPrecisionLabel(asset))}</small>
        </div>
      </div>`;

      // Accuracy metrics grouped by metric name
      const accGroups = [];
      const seenMetric = new Map();
      for (const a of accList) {
        if (!seenMetric.has(a.metric)) {
          const g = { metric: a.metric, floatVal: null, quantVal: null };
          seenMetric.set(a.metric, g);
          accGroups.push(g);
        }
        const g = seenMetric.get(a.metric);
        if (a.model_stage === 'float') g.floatVal = a.value;
        else if (a.model_stage === 'quantized') g.quantVal = a.value;
      }

      if (accGroups.length) {
        if (state.accIdx >= accGroups.length) state.accIdx = 0;
        const ag = accGroups[state.accIdx];
        const lblObj = RAW_DATA.accuracyMetricLabels?.[ag.metric];
        const metricLabel = lblObj ? (state.lang === 'zh' ? lblObj.zh : lblObj.en) : ag.metric;
        const refNum = ag.floatVal != null ? ag.floatVal * 100 : null;
        const devNum = ag.quantVal != null ? ag.quantVal * 100 : null;
        const deltaStr = (refNum != null && devNum != null) ? (devNum - refNum >= 0 ? `+${(devNum - refNum).toFixed(2)}` : (devNum - refNum).toFixed(2)) : '';
        accHTML = `<div class="inst-acc-hd">
            <h3>${t('accTitle')}</h3>
            ${accGroups.length > 1 ? `<div class="acc-metric-tabs">${accGroups.map((g, idx) => `<button type="button" class="${idx === state.accIdx ? 'is-on' : ''}" data-accidx="${idx}">${idx + 1}</button>`).join('')}</div>` : ''}
          </div>
          <div class="acc-tile"><span>${t('accRef')}</span><strong>${refNum != null ? refNum.toFixed(2) : '—'}</strong><small>${esc(metricLabel)}</small></div>
          <div class="acc-tile"><span>${t('accDev')}</span><strong class="is-accent">${devNum != null ? devNum.toFixed(2) : '—'}</strong><small>RDK ${state.chip}${deltaStr ? ` (${deltaStr})` : ''}</small></div>`;
      } else {
        accHTML = `<div class="inst-acc-hd"><h3>${t('accTitle')}</h3></div>
          <div class="acc-tile"><span>PRECISION</span><strong>${esc(getPrecisionLabel(asset))}</strong><small>RDK ${state.chip}</small></div>
          <div class="acc-tile"><span>VALIDATION</span><strong class="is-accent">Passed</strong><small>On-Board</small></div>`;
      }
    } else {
      benchNote = t('benchNoteConv');
      kpiHTML = `<div class="inst-pending-box">
        <strong>${t('pendingBoxTitle')}</strong>
        <p>${t('pendingBoxDesc')}</p>
      </div>`;
      accHTML = `<div class="inst-acc-hd"><h3>Artifact</h3></div>
        <div class="acc-tile"><span>PRECISION</span><strong>${esc(getPrecisionLabel(asset))}</strong><small>${asset.validation?.conversion === 'passed' ? 'Conversion OK' : 'Compiled'}</small></div>
        <div class="acc-tile"><span>SIZE</span><strong class="is-accent">${primaryFile ? fmtBytes(primaryFile.sizeBytes) : '—'}</strong><small>RDK ${state.chip}</small></div>`;
    }

    const qsSteps = buildQuickStartSteps(asset);
    const docs = (state.lang === 'en' && asset.documentsEn) ? asset.documentsEn : asset.documents;
    const statusClass = isOfficial ? 'is-sdk' : isReleased ? 'is-ok' : 'is-conv';
    const statusText = isOfficial ? t('statusSdk') : isReleased ? t('statusVerified') : t('statusConv');

    return `<div class="detail-shell">
      <nav class="breadcrumb">
        <button type="button" data-nav="catalog">← ${t('backCatalog')}</button>
        <span>/</span><button type="button" data-goto-task="${esc(fam.taskKey)}" data-goto-dom="${esc(fam.domain)}">${esc(state.lang === 'zh' ? fam.taskZh : fam.taskEn)}</button><span>/</span>
        <span class="current">${esc(fam.name)}</span>
      </nav>

      <section class="detail-hero ${fam.coverImage ? '' : 'is-text-only'}">
        <div>
          <div class="hero-kicker">
            <span class="pill-task">${esc(state.lang === 'zh' ? fam.taskZh : fam.taskEn)}</span>
            <span style="color:var(--ink-3);">${esc(fam.org)}</span>
          </div>
          <h1>${esc(fam.name)}</h1>
          <p class="lead">${esc(state.lang === 'zh' ? fam.descZh : fam.descEn)}</p>
          <div class="hero-actions">
            <button type="button" class="btn btn-primary" id="open-dl">${svg('dl')} ${t('getModel')}</button>
            ${asset.source ? `<a class="btn btn-secondary" href="${esc(asset.source)}" target="_blank" rel="noopener">${t('repo')} ${svg('ext')}</a>` : ''}
          </div>
        </div>
        ${fam.coverImage ? `<div class="hero-media"><img src="${esc(fam.coverImage)}" alt="${esc(fam.name)}" onerror="this.onerror=null;this.src='assets/pending-cover.svg'"></div>` : ''}
      </section>

      <section class="instrument">
        <div class="inst-rail">
          <div class="inst-rail-title">${t('railTitle')} (${fam.variants.length})</div>
          ${fam.variants.map(v => `<button type="button" class="${v.name === variant.name ? 'is-on' : ''}" data-vname="${esc(v.name)}" title="${esc(v.name)}">${esc(railLabel(v.name, fam.name))}</button>`).join('')}
        </div>

        <div class="inst-center">
          <div class="inst-top-bar">
            <div class="inst-chips">
              ${fam.platforms.map(p => {
                const avail = variant.byChip.has(p);
                return `<button type="button" class="${p === state.chip ? 'is-on' : ''}" data-dchip="${p}" ${avail ? '' : 'disabled'}>RDK ${p}</button>`;
              }).join('')}
            </div>
            ${availConcs.length > 1 ? `<div class="conc-seg">
              ${availConcs.map(c => `<button type="button" class="${state.conc === c ? 'is-on' : ''}" data-conc="${c}">${c === 1 ? t('stream1') : t('stream2')}</button>`).join('')}
            </div>` : ''}
          </div>

          ${kpiHTML}

          ${asset.reportDataUrl ? `<div class="inst-footer-row">
            <button type="button" class="inst-report-link" data-open-report="${esc(asset.id)}">${t('viewReport')}</button>
          </div>` : ''}
        </div>

        <div class="inst-acc">${accHTML}</div>
      </section>

      <div class="detail-lower">
        <div class="detail-col">
          <section class="box-sec">
            <div class="box-sec-hd">
              <h2>${t('qsTitle')}</h2>
              ${asset.source ? `<a href="${esc(asset.source)}" target="_blank" rel="noopener">${t('fullGuide')}</a>` : ''}
            </div>
            <div class="qs-list">
              ${qsSteps.map((s, idx) => `<div class="code-card">
                <div class="code-card-hd">
                  <span><span class="step-badge">${idx + 1}</span>${esc(s.title)}</span>
                  <button type="button" class="copy-btn" data-copy="${esc(s.cmd)}">${svg('copy')} <span>${t('copy')}</span></button>
                </div>
                <pre><code>${esc(s.cmd)}</code></pre>
              </div>`).join('')}
            </div>
          </section>

          <section class="box-sec">
            <div class="box-sec-hd"><h2>${t('propsTitle')}</h2></div>
            <dl class="spec-grid">
              <div class="spec-item"><dt>Variant</dt><dd>${esc(asset.variantName)}</dd></div>
              <div class="spec-item"><dt>Target Hardware</dt><dd>${esc(asset.hardware || 'RDK ' + state.chip)}</dd></div>
              <div class="spec-item"><dt>Input Shape</dt><dd>${esc(asset.shape || '—')}</dd></div>
              <div class="spec-item"><dt>Precision</dt><dd>${esc(getPrecisionLabel(asset))}</dd></div>
              <div class="spec-item"><dt>Artifact</dt><dd><code>${esc(primaryFile?.filename || '—')}</code> (${primaryFile ? fmtBytes(primaryFile.sizeBytes) : '—'})</dd></div>
              ${asset.accuracyEvaluation?.dataset ? `<div class="spec-item"><dt>Eval Dataset</dt><dd>${esc(asset.accuracyEvaluation.dataset)} (${asset.accuracyEvaluation.images?.toLocaleString() || '—'} imgs)</dd></div>` : ''}
              <div class="spec-item"><dt>Sample Path</dt><dd><code>${esc(asset.samplePath || asset.sample || '—')}</code></dd></div>
            </dl>
          </section>
        </div>

        <aside class="detail-col">
          <section class="box-sec">
            <div class="box-sec-hd"><h2>${t('resTitle')}</h2></div>
            ${asset.source ? `<a class="res-link" href="${esc(asset.source)}" target="_blank" rel="noopener"><span>${t('resSample')}</span>${svg('ext')}</a>` : ''}
            ${asset.upstreamModelUrl ? `<a class="res-link" href="${esc(asset.upstreamModelUrl)}" target="_blank" rel="noopener"><span>${t('resUpstream')}</span>${svg('ext')}</a>` : ''}
            ${asset.reportSourceUrl ? `<a class="res-link" href="${esc(asset.reportSourceUrl)}" target="_blank" rel="noopener"><span>${t('resOeHtml')}</span>${svg('ext')}</a>` : ''}
            ${asset.officialBenchmark?.source?.url ? `<a class="res-link" href="${esc(asset.officialBenchmark.source.url)}" target="_blank" rel="noopener"><span>${t('resOfficialBench')}</span>${svg('ext')}</a>` : ''}
            ${asset.accuracyEvaluation?.report_url ? `<a class="res-link" href="${esc(asset.accuracyEvaluation.report_url)}" target="_blank" rel="noopener"><span>${t('resEval')}</span>${svg('ext')}</a>` : ''}
            ${docs?.runtime ? `<a class="res-link" href="${REMOTE_BASE + esc(docs.runtime)}" target="_blank" rel="noopener"><span>${t('resDocRuntime')}</span>${svg('ext')}</a>` : ''}
            ${docs?.conversion ? `<a class="res-link" href="${REMOTE_BASE + esc(docs.conversion)}" target="_blank" rel="noopener"><span>${t('resDocConv')}</span>${svg('ext')}</a>` : ''}
            <div style="margin-top:16px;padding-top:16px;border-top:1px solid var(--line);">
              <div style="font-size:11px;color:var(--ink-3);text-transform:uppercase;font-weight:650;margin-bottom:6px;">${t('licTitle')}</div>
              ${asset.licenseUrl
                ? `<a href="${esc(asset.licenseUrl)}" target="_blank" rel="noopener" style="font-size:13.5px;font-weight:600;color:var(--accent-text);">${esc(asset.licenseName || 'See License')} ↗</a>`
                : `<div style="font-size:13.5px;font-weight:600;">${esc(asset.licenseName || '—')}</div>`}
            </div>
          </section>
        </aside>
      </div>
    </div>`;
  }

  /* ========================================================================
     VIEW 3: Live OE Conversion Reports (576 Real Reports from GitHub Pages)
     ======================================================================== */
  async function loadReportData(asset) {
    if (!asset?.reportDataUrl) return null;
    if (REPORT_CACHE.has(asset.id)) return REPORT_CACHE.get(asset.id);
    const url = REMOTE_BASE + asset.reportDataUrl;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const json = await res.json();
    REPORT_CACHE.set(asset.id, json);
    return json;
  }

  function utilSparkline(bars) {
    const peak = Math.max(...bars, 0.001);
    const sampled = bars.length > 28 ? bars.filter((_, i) => i % Math.ceil(bars.length / 28) === 0) : bars;
    return `<span class="util-strip" title="BPU utilization">${sampled.map(v => `<i style="height:${Math.max(12, Math.round((v / peak) * 100))}%"></i>`).join('')}</span>`;
  }

  function renderReports() {
    let asset = ASSET_BY_ID.get(state.repAssetId);
    if (!asset || !asset.reportDataUrl) {
      asset = REPORT_ASSETS.find(a => a.id === 'ultralytics-yolo-yolo11-detect-n-s600') || REPORT_ASSETS[0];
      state.repAssetId = asset.id;
    }

    // Build family selector + variant/chip selector for reports
    const repFamIds = [...new Set(REPORT_ASSETS.map(a => a.catalogId))];
    const curFamAssets = REPORT_ASSETS.filter(a => a.catalogId === asset.catalogId);

    const cached = REPORT_CACHE.get(asset.id);
    let bodyHTML = '';

    if (cached === undefined) {
      bodyHTML = `<div class="loading-card">${t('repLoading')}</div>`;
      // trigger async fetch
      loadReportData(asset).then(() => {
        if (state.view === 'reports' && state.repAssetId === asset.id) render();
      }).catch(() => {
        REPORT_CACHE.set(asset.id, { __error: true });
        if (state.view === 'reports' && state.repAssetId === asset.id) render();
      });
    } else if (cached?.__error) {
      bodyHTML = `<div class="loading-card">
        <p style="margin-bottom:12px;">${t('repError')}</p>
        ${asset.reportSourceUrl ? `<a class="btn btn-primary btn-sm" href="${esc(asset.reportSourceUrl)}" target="_blank" rel="noopener">${t('repOpenHtml')}</a>` : ''}
      </div>`;
    } else {
      const data = cached;
      const agg = data.aggregate || {};
      const quant = data.quantization || {};
      const sum = quant.summary || {};
      const weakest = sum.weakest_node;
      const profiler = data.board_measurement;
      const latBoard = profiler?.bpu_inference_ms?.avg_time ?? getLatency1(asset);
      const fpsBoard = profiler?.fps ?? (asset.benchmark?.performance || []).find(p => p.metric === 'throughput' && (p.concurrency || 1) === 1)?.value;
      const hasMultiComp = Object.keys(data.components || {}).length > 1;
      const latEst = hasMultiComp ? null : agg.latency_ms;
      const fpsEst = hasMultiComp ? null : (agg.fps_derived ?? (data.subgraphs?.length === 1 ? data.subgraphs[0].perf?.fps : null));

      const kpiStrip = `<div class="kpi-strip">
        <div class="kpi-tile"><span>Est. / Measured</span><strong>${latEst != null ? fmtNum(latEst) : '—'}${latBoard != null ? ` / ${fmtNum(latBoard)}` : ''} ms</strong></div>
        <div class="kpi-tile"><span>Est. / Measured FPS</span><strong>${fmtNum(fpsEst, 0)}${fpsBoard != null ? ` / ${fmtNum(fpsBoard, 0)}` : ''}</strong></div>
        <div class="kpi-tile"><span>Estimated DDR</span><strong>${agg.ddr_mb_per_frame != null ? fmtNum(agg.ddr_mb_per_frame, 1) + ' MB' : '—'}</strong></div>
        <div class="kpi-tile"><span>BPU OPs</span><strong>${agg.bpu_ops_per_frame != null ? fmtNum(agg.bpu_ops_per_frame / 1e9, 2) + ' G' : '—'}</strong></div>
        <div class="kpi-tile"><span>Quantized Nodes</span><strong>${sum.total_nodes != null ? sum.total_nodes + ' layers' : '—'}</strong></div>
        <div class="kpi-tile"><span>Lowest Cosine</span><strong class="${weakest ? (weakest.cosine >= 0.99 ? 'cos-good' : weakest.cosine >= 0.95 ? 'cos-mid' : 'cos-low') : ''}">${weakest ? fmtNum(weakest.cosine, 4) : '—'}</strong>${weakest ? `<small title="${esc(weakest.name)}">${esc(weakest.name.split('/').slice(-2).join('/'))}</small>` : ''}</div>
      </div>`;

      if (state.repTab === 'overview') {
        const subgraphs = data.subgraphs || [];
        const inputs = data.io?.inputs || [];
        const outputs = data.io?.outputs || [];
        const tc = data.toolchain || {};
        const tcPairs = [
          ['march', data.target?.march], ['hbdk', tc.hbdk], ['hb_compile', tc.hb_compile],
          ['hmct', tc.hmct], ['hb_mapper', tc.hb_mapper], ['horizon_nn', tc.horizon_nn], ['runtime', tc.runtime]
        ].filter(([, v]) => v);

        bodyHTML = `${kpiStrip}
        <div class="rep-duo">
          <section class="box-sec">
            <div class="box-sec-hd"><h2>${t('repCompEst')}</h2></div>
            ${subgraphs.length ? subgraphs.map(sg => `<div class="subg-row">
              <div class="subg-info">
                <code>${esc(sg.name)}</code>
                <div class="subg-stats"><span>${fmtNum(sg.perf?.latency_ms)} ms</span><span>${fmtNum(sg.perf?.fps, 0)} FPS</span><span>${fmtNum(sg.perf?.ddr_mb_per_frame, 1)} MB DDR</span></div>
              </div>
              ${sg.intervals?.utilization?.length ? utilSparkline(sg.intervals.utilization) : ''}
            </div>`).join('') : '<p style="color:var(--ink-3);">—</p>'}
          </section>

          <section class="box-sec">
            <div class="box-sec-hd"><h2>${t('repBoardMsr')}</h2></div>
            ${profiler ? `
              ${profiler.bpu_inference_ms ? `<div class="board-row"><span>BPU Inference</span><b>${fmtNum(profiler.bpu_inference_ms.avg_time)} ms</b></div>` : ''}
              ${profiler.stages?.generate_task_ms ? `<div class="board-row"><span>Task Generation</span><b>${fmtNum(profiler.stages.generate_task_ms.avg_time)} ms</b></div>` : ''}
              ${profiler.cpu_inference_ms?.avg_time > 0 ? `<div class="board-row"><span>CPU Dequant / Fallback</span><b>${fmtNum(profiler.cpu_inference_ms.avg_time)} ms<small>${profiler.cpu_op_count ? `${profiler.cpu_op_count} ops` : ''}</small></b></div>` : ''}
              <div class="board-row is-total"><span>Total Average</span><b>${fmtNum(profiler.average_latency_ms)} ms<small>${fmtNum(profiler.fps, 1)} FPS</small></b></div>
            ` : `<p style="color:var(--ink-3);font-size:13px;">${latBoard != null ? `Catalog Runtime (1-stream): ${fmtNum(latBoard)} ms · ${fmtNum(fpsBoard, 0)} FPS` : t('benchNoteConv')}</p>`}
          </section>
        </div>

        <section class="box-sec" style="display:flex;flex-direction:column;gap:18px;">
          <div>
            <div style="font-size:12px;font-weight:650;color:var(--ink-3);margin-bottom:8px;">${t('repInputs')}</div>
            <div class="io-chips">${inputs.map(x => `<span class="io-chip"><b>${esc(x.name)}</b><span>${esc((x.shape || []).join('×'))} · ${esc(x.dtype)}</span></span>`).join('') || '—'}</div>
          </div>
          <div>
            <div style="font-size:12px;font-weight:650;color:var(--ink-3);margin-bottom:8px;">${t('repOutputs')}</div>
            <div class="io-chips">${outputs.map(x => `<span class="io-chip"><b>${esc(x.name)}</b><span>${esc((x.shape || []).join('×'))} · ${esc(x.dtype)}</span></span>`).join('') || '—'}</div>
          </div>
          <div>
            <div style="font-size:12px;font-weight:650;color:var(--ink-3);margin-bottom:8px;">${t('repToolchain')}</div>
            <div class="io-chips">${tcPairs.map(([k, v]) => `<span class="io-chip"><b>${esc(k)}</b><span>${esc(v)}</span></span>`).join('') || '—'}</div>
          </div>
        </section>`;
      } else if (state.repTab === 'quant') {
        const allNodes = quant.nodes || [];
        const units = [...new Set(allNodes.map(n => n.on).filter(Boolean))];
        const ops = [...new Set(allNodes.map(n => n.type).filter(Boolean))].sort();
        const filtered = allNodes.filter(n => {
          if (state.repUnit && n.on !== state.repUnit) return false;
          if (state.repOp && n.type !== state.repOp) return false;
          if (state.repQ) {
            const q = state.repQ.toLowerCase();
            if (!String(n.name).toLowerCase().includes(q) && !String(n.type).toLowerCase().includes(q)) return false;
          }
          return true;
        });
        const shown = filtered.slice(0, state.repLimit);
        const qOutputs = quant.outputs || [];

        bodyHTML = `${kpiStrip}
        <div class="rep-table-card">
          <div class="rep-toolbar">
            <label class="search-bar">${svg('search')}<input id="rep-q" value="${esc(state.repQ)}" placeholder="${t('repSearch')}"></label>
            ${customSelect('rep-unit', [{ value: '', label: t('unitAll') }, ...units.map(u => ({ value: u, label: u }))], state.repUnit)}
            ${customSelect('rep-op', [{ value: '', label: t('opAll') }, ...ops.map(o => ({ value: o, label: o }))], state.repOp)}
            <span style="margin-left:auto;font-size:12px;color:var(--ink-3);" class="tnum">${t('repShowing')(shown.length, filtered.length)}</span>
          </div>
          <div style="overflow-x:auto;">
            <table class="rep-table">
              <thead><tr><th>Node</th><th>Unit</th><th>Op Type</th><th>Cosine Similarity</th><th>Threshold</th><th>Dtype</th></tr></thead>
              <tbody>
                ${shown.map(n => `<tr>
                  <td><code>${esc(n.name)}</code></td>
                  <td><span class="hw-chip">${esc(n.on || '—')}</span></td>
                  <td>${esc(n.type || '—')}</td>
                  <td class="${n.cosine == null ? '' : n.cosine >= 0.99 ? 'cos-good' : n.cosine >= 0.95 ? 'cos-mid' : 'cos-low'}">${n.cosine == null ? '—' : Number(n.cosine).toFixed(6)}</td>
                  <td>${n.threshold == null ? '—' : fmtNum(n.threshold, 4)}</td>
                  <td><code>${esc(n.dtype || '—')}</code></td>
                </tr>`).join('')}
              </tbody>
            </table>
          </div>
          ${filtered.length > shown.length ? `<div style="padding:12px;text-align:center;border-top:1px solid var(--line);background:var(--panel);">
            <button type="button" class="btn btn-secondary btn-sm" id="rep-more">显示全部 ${filtered.length} 层</button>
          </div>` : ''}
        </div>
        ${qOutputs.length ? `<div class="rep-table-card">
          <div class="rep-toolbar"><strong style="font-size:13px;">${t('repOutCmp')}</strong></div>
          <div style="overflow-x:auto;">
            <table class="rep-table">
              <thead><tr><th>Output</th><th>Cosine</th><th>L1</th><th>L2</th><th>Chebyshev</th></tr></thead>
              <tbody>
                ${qOutputs.map(o => `<tr>
                  <td><code>${esc(o.name)}</code></td>
                  <td class="${o.cosine >= 0.99 ? 'cos-good' : o.cosine >= 0.95 ? 'cos-mid' : 'cos-low'}">${fmtNum(o.cosine, 6)}</td>
                  <td>${fmtNum(o.l1_distance, 4)}</td>
                  <td>${fmtNum(o.l2_distance, 6)}</td>
                  <td>${fmtNum(o.chebyshev_distance, 4)}</td>
                </tr>`).join('')}
              </tbody>
            </table>
          </div>
        </div>` : ''}`;
      } else {
        const rawText = JSON.stringify(data, null, 2);
        bodyHTML = `<div class="code-card">
          <div class="code-card-hd">
            <span>${esc(asset.reportDataUrl)}</span>
            <button type="button" class="copy-btn" data-copy="${esc(rawText)}">${svg('copy')} <span>${t('copy')}</span></button>
          </div>
          <pre style="max-height:540px;overflow:auto;"><code>${esc(rawText.slice(0, 40000))}${rawText.length > 40000 ? '\n… (truncated in preview, copy for full JSON)' : ''}</code></pre>
        </div>`;
      }
    }

    return `<div class="rep-shell">
      <nav class="breadcrumb">
        <button type="button" data-nav="catalog">← ${t('backCatalog')}</button>
        <span>/</span><span class="current">${t('repTitle')}</span>
      </nav>

      <section class="rep-head-card">
        <div class="rep-head-row">
          <div>
            <h1>${esc(asset.variantName)} · RDK ${esc(asset.releasePlatform)}</h1>
            <div class="rep-head-sub">${esc(asset.name)} · ${esc(asset.id)}</div>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <button type="button" class="btn btn-secondary btn-sm" data-open="${esc(asset.catalogId)}">${t('repBack')}</button>
            ${asset.reportSourceUrl ? `<a class="btn btn-secondary btn-sm" href="${esc(asset.reportSourceUrl)}" target="_blank" rel="noopener">${t('repOpenHtml')}</a>` : ''}
          </div>
        </div>

        <div class="rep-picker-row">
          ${customSelect('rep-fam', repFamIds.map(cid => ({ value: cid, label: FAM_BY_ID.get(cid)?.name || cid })), asset.catalogId)}
          ${customSelect('rep-asset', curFamAssets.map(a => ({ value: a.id, label: `${a.variantName} (${a.releasePlatform})` })), asset.id)}
        </div>

        <div class="rep-tabs">
          <button type="button" class="rep-tab ${state.repTab === 'overview' ? 'is-active' : ''}" data-rtab="overview">${t('repOverview')}</button>
          <button type="button" class="rep-tab ${state.repTab === 'quant' ? 'is-active' : ''}" data-rtab="quant">${t('repQuant')}</button>
          <button type="button" class="rep-tab ${state.repTab === 'raw' ? 'is-active' : ''}" data-rtab="raw">${t('repRaw')}</button>
        </div>
      </section>

      ${bodyHTML}
    </div>`;
  }

  /* ========================================================================
     Download Modal (Real OSS URLs + Real Size / Latency / Accuracy)
     ======================================================================== */
  function renderDialog(preserveScroll = false) {
    const dlg = document.getElementById('download-dialog');
    const prevScroll = preserveScroll ? (dlg.querySelector('.dlg-body')?.scrollTop || 0) : 0;
    const fam = FAM_BY_ID.get(state.catalogId) || FAMILIES[0];
    if (!fam.platforms.includes(state.dlChip)) state.dlChip = fam.platforms[0];

    const chipAssets = fam.variants
      .map(v => v.byChip.get(state.dlChip))
      .filter(Boolean);

    let selAsset = chipAssets.find(a => a.variantName === state.dlVariantName) || chipAssets[0];
    if (selAsset) state.dlVariantName = selAsset.variantName;
    const primary = selAsset?.assets?.[0];

    dlg.innerHTML = `<div class="dlg-shell">
      <div class="dlg-hd">
        <div><span>${t('dlgKicker')}</span><h2>${esc(fam.name)}</h2></div>
        <button type="button" id="close-dlg" style="padding:6px;color:var(--ink-3);" aria-label="Close">${svg('x')}</button>
      </div>
      <div class="dlg-body">
        <div class="dlg-step">
          <h3>${t('dlgChip')}</h3>
          <div class="dlg-chips">
            ${fam.platforms.map(p => {
              const cnt = fam.variants.filter(v => v.byChip.has(p)).length;
              return `<div class="dlg-choice ${p === state.dlChip ? 'is-sel' : ''}" data-dl-c="${p}">
                <div><div class="dlg-ctitle">RDK ${p}</div><div class="dlg-csub">${t('dlgVars')(cnt)}</div></div>
              </div>`;
            }).join('')}
          </div>
        </div>
        <div class="dlg-step">
          <h3>${t('dlgSize')}</h3>
          <div class="dlg-list">
            ${chipAssets.map(a => {
              const file = a.assets?.[0];
              const lat = getLatency1(a);
              const ob = a.officialBenchmark?.metrics;
              const qAcc = (a.benchmark?.accuracy || []).find(x => x.model_stage === 'quantized');
              const accLbl = qAcc ? (RAW_DATA.accuracyMetricLabels?.[qAcc.metric]?.[state.lang] || qAcc.metric) : (ob?.decode_tokens_per_second ? 'Decode' : 'Precision');
              const col1 = lat != null ? `${lat.toFixed(2)} ms` : ob?.ttft_ms != null ? `${ob.ttft_ms} ms` : '—';
              const col2 = qAcc ? `${(qAcc.value * 100).toFixed(2)}%` : ob?.decode_tokens_per_second != null ? `${ob.decode_tokens_per_second} t/s` : getPrecisionLabel(a);
              return `<div class="dlg-choice ${a.id === selAsset?.id ? 'is-sel' : ''}" data-dl-v="${esc(a.variantName)}">
                <div class="dlg-ctitle">${esc(a.variantName)}</div>
                <div class="dlg-stats">
                  <div><b>${col1}</b><span>${lat != null ? t('dlgLat') : 'TTFT'}</span></div>
                  <div><b>${col2}</b><span>${esc(accLbl.slice(0, 12))}</span></div>
                  <div><b>${file ? fmtBytes(file.sizeBytes) : '—'}</b><span>${t('dlgFileSz')}</span></div>
                </div>
              </div>`;
            }).join('')}
          </div>
        </div>
      </div>
      <div class="dlg-ft">
        <div class="dlg-file">
          <span>${t('dlgArt')}</span>
          <code title="${esc(primary?.filename || '')}">${esc(primary?.filename || '—')}</code>
        </div>
        ${primary?.url
          ? `<a class="btn btn-primary" href="${esc(primary.url)}" target="_blank" rel="noopener" id="do-dl">${svg('dl')} ${t('dlgBtn')}</a>`
          : `<button type="button" class="btn btn-primary" disabled>${t('dlgBtn')}</button>`}
      </div>
    </div>`;

    const dlgBody = dlg.querySelector('.dlg-body');
    if (dlgBody && preserveScroll) dlgBody.scrollTop = prevScroll;

    dlg.querySelector('#close-dlg').onclick = () => dlg.close();
    dlg.querySelectorAll('[data-dl-c]').forEach(el => el.onclick = () => { state.dlChip = el.dataset.dlC; renderDialog(true); });
    dlg.querySelectorAll('[data-dl-v]').forEach(el => el.onclick = () => { state.dlVariantName = el.dataset.dlV; renderDialog(true); });
  }

  /* ========================================================================
     Routing, Rendering & Event Binding
     ======================================================================== */
  let toastTimer = null;
  function showToast(msg) {
    const el = document.getElementById('toast');
    el.textContent = msg;
    el.classList.add('is-show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('is-show'), 2000);
  }

  function closeSelects() {
    document.querySelectorAll('.ui-select-trigger[aria-expanded="true"]').forEach(b => {
      b.setAttribute('aria-expanded', 'false');
      b.nextElementSibling.hidden = true;
    });
  }

  function syncHash() {
    let target = '#catalog';
    if (state.view === 'detail' && state.catalogId) target = `#model/${encodeURIComponent(state.catalogId)}`;
    else if (state.view === 'reports') target = state.repAssetId ? `#reports/${encodeURIComponent(state.repAssetId)}` : '#reports';
    if (location.hash !== target) history.replaceState(null, '', target);
  }

  function applyHash() {
    const h = decodeURIComponent(location.hash || '');
    if (h.startsWith('#model/')) {
      const key = h.slice(7);
      if (FAM_BY_ID.has(key)) {
        state.view = 'detail';
        state.catalogId = key;
        state.variantName = null;
        state.accIdx = 0;
        return;
      }
      if (ASSET_BY_ID.has(key)) {
        const a = ASSET_BY_ID.get(key);
        state.view = 'detail';
        state.catalogId = a.catalogId;
        state.variantName = a.variantName;
        state.chip = a.releasePlatform || 'S600';
        state.accIdx = 0;
        return;
      }
    } else if (h.startsWith('#reports')) {
      state.view = 'reports';
      const aid = h.startsWith('#reports/') ? h.slice(9) : null;
      if (aid && ASSET_BY_ID.has(aid)) state.repAssetId = aid;
      return;
    }
    state.view = 'catalog';
  }

  function render() {
    document.documentElement.dataset.theme = state.theme;
    document.documentElement.lang = state.lang === 'zh' ? 'zh-CN' : 'en';
    const themeBtn = document.getElementById('theme-toggle');
    themeBtn.innerHTML = state.theme === 'dark' ? svg('sun') : svg('moon');
    themeBtn.title = state.theme === 'dark' ? `${t('themeLight')} (T)` : `${t('themeDark')} (T)`;
    document.querySelectorAll('[data-lang]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.lang === state.lang)));

    if (!RAW_DATA) return;
    syncHash();
    const app = document.getElementById('app');
    const prevFilterScroll = app.querySelector('.filter-card')?.scrollTop || 0;
    const prevRailScroll = app.querySelector('.inst-rail')?.scrollTop || 0;
    if (!FAMILIES.length) app.innerHTML = '<div class="empty-state"><h3>当前目录暂未发布任何模型。</h3></div>';
    else if (state.view === 'catalog') app.innerHTML = renderCatalog();
    else if (state.view === 'detail') app.innerHTML = renderDetail();
    else app.innerHTML = renderReports();
    if (prevFilterScroll) { const fc = app.querySelector('.filter-card'); if (fc) fc.scrollTop = prevFilterScroll; }
    if (prevRailScroll) { const rail = app.querySelector('.inst-rail'); if (rail) rail.scrollTop = prevRailScroll; }
    bind();
  }

  function bind() {
    document.querySelectorAll('.ui-select').forEach(sel => {
      const id = sel.dataset.sel;
      const trig = sel.querySelector('.ui-select-trigger');
      const menu = sel.querySelector('.ui-select-menu');
      trig.onclick = e => {
        e.stopPropagation();
        const open = trig.getAttribute('aria-expanded') === 'true';
        closeSelects();
        if (!open) { trig.setAttribute('aria-expanded', 'true'); menu.hidden = false; }
      };
      menu.querySelectorAll('li').forEach(li => li.onclick = e => {
        e.stopPropagation();
        closeSelects();
        if (id === 'sort') state.sort = li.dataset.val;
        else if (id === 'rep-unit') { state.repUnit = li.dataset.val; state.repLimit = 120; }
        else if (id === 'rep-op') { state.repOp = li.dataset.val; state.repLimit = 120; }
        else if (id === 'rep-fam') {
          const first = REPORT_ASSETS.find(a => a.catalogId === li.dataset.val);
          if (first) { state.repAssetId = first.id; state.repQ = ''; state.repUnit = ''; state.repOp = ''; state.repLimit = 120; }
        } else if (id === 'rep-asset') {
          state.repAssetId = li.dataset.val; state.repQ = ''; state.repUnit = ''; state.repOp = ''; state.repLimit = 120;
        }
        render();
      });
    });

    const q = document.getElementById('cat-q');
    if (q) q.oninput = e => {
      const pos = e.target.selectionStart; state.q = e.target.value; render();
      const nx = document.getElementById('cat-q'); if (nx) { nx.focus(); nx.setSelectionRange(pos, pos); }
    };
    const clearQ = document.getElementById('clear-q');
    if (clearQ) clearQ.onclick = () => { state.q = ''; render(); document.getElementById('cat-q')?.focus(); };

    const rq = document.getElementById('rep-q');
    if (rq) rq.oninput = e => {
      const pos = e.target.selectionStart; state.repQ = e.target.value; state.repLimit = 120; render();
      const nx = document.getElementById('rep-q'); if (nx) { nx.focus(); nx.setSelectionRange(pos, pos); }
    };
    const repMore = document.getElementById('rep-more');
    if (repMore) repMore.onclick = () => { state.repLimit = 10000; render(); };

    const doReset = () => { state.q = ''; state.domain = null; state.task = null; state.chips.clear(); state.onlyVerified = false; render(); };
    const resetBtn = document.getElementById('reset-all');
    if (resetBtn) resetBtn.onclick = doReset;
    const emptyReset = document.getElementById('empty-reset');
    if (emptyReset) emptyReset.onclick = doReset;

    const tv = document.getElementById('toggle-verified');
    if (tv) tv.onclick = () => { state.onlyVerified = !state.onlyVerified; render(); };
    document.querySelectorAll('[data-dom]').forEach(b => b.onclick = () => {
      const d = b.dataset.dom; state.domain = (state.domain === d && !state.task) ? null : d; state.task = null; render();
    });
    document.querySelectorAll('[data-task]').forEach(b => b.onclick = () => {
      state.task = state.task === b.dataset.task ? null : b.dataset.task; state.domain = b.dataset.parent; render();
    });
    document.querySelectorAll('[data-chip-chk]').forEach(el => el.onchange = () => {
      el.checked ? state.chips.add(el.dataset.chipChk) : state.chips.delete(el.dataset.chipChk); render();
    });
    document.querySelectorAll('[data-rm]').forEach(b => b.onclick = () => {
      const k = b.dataset.rm;
      if (k === 'verified') state.onlyVerified = false;
      else if (k === 'domain') { state.domain = null; state.task = null; }
      else if (k === 'task') state.task = null;
      else if (k.startsWith('chip:')) state.chips.delete(k.slice(5));
      render();
    });

    const openModel = cid => {
      if (!FAM_BY_ID.has(cid)) return;
      state.catalogId = cid;
      state.variantName = null;
      state.chip = FAM_BY_ID.get(cid).platforms[0] || 'S600';
      state.conc = 1;
      state.accIdx = 0;
      state.popover = null;
      state.view = 'detail';
      window.scrollTo(0, 0);
      render();
    };
    document.querySelectorAll('[data-open]').forEach(el => {
      el.onclick = () => openModel(el.dataset.open);
      el.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openModel(el.dataset.open); } };
    });

    document.querySelectorAll('[data-vname]').forEach(b => b.onclick = () => { state.variantName = b.dataset.vname; state.accIdx = 0; state.popover = null; render(); });
    document.querySelectorAll('[data-dchip]').forEach(b => b.onclick = () => { state.chip = b.dataset.dchip; state.popover = null; render(); });
    document.querySelectorAll('[data-conc]').forEach(b => b.onclick = () => { state.conc = Number(b.dataset.conc); state.popover = null; render(); });
    document.querySelectorAll('[data-accidx]').forEach(b => b.onclick = () => { state.accIdx = Number(b.dataset.accidx); render(); });
    document.querySelectorAll('[data-pop]').forEach(b => b.onclick = e => {
      e.stopPropagation(); state.popover = state.popover === b.dataset.pop ? null : b.dataset.pop; render();
    });
    document.querySelectorAll('[data-open-report]').forEach(b => b.onclick = () => {
      state.repAssetId = b.dataset.openReport; state.repTab = 'overview'; state.repQ = ''; state.repUnit = ''; state.repOp = ''; state.repLimit = 120;
      state.view = 'reports'; window.scrollTo(0, 0); render();
    });
    document.querySelectorAll('[data-rtab]').forEach(b => b.onclick = () => { state.repTab = b.dataset.rtab; render(); });
    document.querySelectorAll('main [data-nav]').forEach(b => b.onclick = () => { state.view = b.dataset.nav; window.scrollTo(0, 0); render(); });
    document.querySelectorAll('[data-goto-task]').forEach(b => b.onclick = () => {
      const dom = b.dataset.gotoDom;
      const tk = b.dataset.gotoTask;
      const subTasks = getDomainTasks(dom);
      state.q = '';
      state.chips.clear();
      state.onlyVerified = false;
      state.domain = dom;
      state.task = subTasks.length > 1 ? tk : null;
      state.view = 'catalog';
      window.scrollTo(0, 0);
      render();
    });

    document.querySelectorAll('[data-copy]').forEach(b => b.onclick = async () => {
      try { await navigator.clipboard.writeText(b.dataset.copy); } catch {}
      b.classList.add('is-copied'); b.innerHTML = `${svg('check')} <span>${t('copied')}</span>`; showToast(t('toastCopied'));
      setTimeout(() => { b.classList.remove('is-copied'); b.innerHTML = `${svg('copy')} <span>${t('copy')}</span>`; }, 1500);
    });

    const od = document.getElementById('open-dl');
    if (od) od.onclick = () => { state.dlChip = state.chip; state.dlVariantName = state.variantName; renderDialog(); document.getElementById('download-dialog').showModal(); };
  }

  document.getElementById('brand-link').onclick = e => { e.preventDefault(); state.view = 'catalog'; window.scrollTo(0, 0); render(); };
  document.querySelectorAll('.nav-tab').forEach(b => b.onclick = () => { state.view = b.dataset.nav; window.scrollTo(0, 0); render(); });
  document.getElementById('theme-toggle').onclick = () => {
    state.theme = state.theme === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('rdk-mz-routea-theme', state.theme); } catch {}
    render();
  };
  document.querySelectorAll('[data-lang]').forEach(b => b.onclick = () => { state.lang = b.dataset.lang; render(); });
  document.addEventListener('click', () => { closeSelects(); if (state.popover) { state.popover = null; render(); } });
  document.getElementById('download-dialog').addEventListener('click', e => { if (e.target === e.currentTarget) e.currentTarget.close(); });
  window.addEventListener('hashchange', () => { if (!RAW_DATA) return; applyHash(); render(); });
  document.addEventListener('keydown', e => {
    const inField = ['INPUT', 'TEXTAREA'].includes(document.activeElement?.tagName);
    if (e.key === '/' && state.view === 'catalog' && !inField) { e.preventDefault(); document.getElementById('cat-q')?.focus(); }
    else if ((e.key === 't' || e.key === 'T') && !inField) { document.getElementById('theme-toggle')?.click(); }
    else if (e.key === 'Escape') { closeSelects(); if (state.popover) { state.popover = null; render(); } }
  });

  if (window.MODEL_DATA) {
    buildCatalog(window.MODEL_DATA);
    applyHash();
    render();
  } else {
    document.getElementById('app').innerHTML = '<div class="empty-state"><h3>当前目录暂未发布任何模型。</h3></div>';
  }
})();
