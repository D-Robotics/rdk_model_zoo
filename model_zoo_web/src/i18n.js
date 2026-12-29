(() => {
  'use strict';

  const storageKey = 'rdk-model-zoo-language';
  let locale = 'zh';
  try {
    const stored = localStorage.getItem(storageKey);
    if (stored === 'en' || stored === 'zh') locale = stored;
  } catch {
    // Language switching remains available when storage is blocked.
  }

  const messages = {
    '关闭 Ask AI': 'Close Ask AI',
    '向 Ask AI 发消息': 'Message Ask AI',
    '继续提问': 'Ask a follow-up',
    '询问模型': 'Ask about a model',
    '发送': 'Send',
    '提交模型需求': 'Request a model',
    '询问此模型': 'Ask about this model',
    '申请收录公开模型': 'Request a public model',
    '编译我的模型': 'Compile my model',
    '需求类型': 'Request type',
    '模型名称': 'Model name',
    '目标板卡': 'Target board',
    '选择板卡': 'Select board',
    '官方来源 URL': 'Official source URL',
    '模型任务': 'Model task',
    '选择任务': 'Select task',
    '联系邮箱': 'Contact email',
    '使用场景': 'Use case',
    '希望在目标板卡上完成什么任务？': 'What do you want to do on the target board?',
    '例如：目标检测模型': 'For example: object detection model',
    '例如：1 × 3 × 640 × 640': 'For example: 1 × 3 × 640 × 640',
    '选择文件': 'Choose file',
    '未选择文件': 'No file selected',
    '输入形状': 'Input shape',
    '校准与评测资料': 'Calibration and evaluation data',
    '数据来源、前后处理、参考指标': 'Data source, pre/post-processing and reference metrics',
    '查看预览': 'Preview request',
    '当前目录暂未发布任何模型。': 'No models have been published to this catalog yet.',
    '没有匹配的模型': 'No matching models',
    '试试其他关键词，或清除筛选条件。': 'Try another search term or clear the filters.',
    '主导航': 'Main navigation',
    '跳转到模型': 'Skip to models',
    'OE 转换报告': 'OE conversion reports',
    '暂未发布任何 OE 报告': 'No OE reports have been published',
    '当前尚无可浏览的转换报告。': 'There are no conversion reports to browse yet.',
    '返回模型目录': 'Back to models',
    '返回模型详情': 'Back to model details',
    '报告库': 'Report library',
    '搜索报告': 'Search reports',
    '没有匹配的报告': 'No matching reports',
    '暂无匹配的 OE 报告': 'No matching OE reports',
    '查看全部报告': 'View all reports',
    '性能报告': 'Performance report',
    '编译报告': 'Compiler report',
    '筛选模型': 'Filter models',
    '筛选条件': 'Filters',
    '清除筛选': 'Clear filters',
    '搜索模型': 'Search models',
    '任务类型': 'Task type',
    '硬件平台': 'Hardware',
    '模型状态': 'Model status',
    '全部': 'All',
    '模型可下载': 'Model available',
    '板测完成': 'Board verified',
    '已转换': 'Converted',
    '模型可下载 · 板端待测': 'Model available · Board tests pending',
    '待实测': 'Not measured',
    '差值（百分点）': 'Difference (percentage points)',
    '运行模型': 'Run model',
    '模型系列参考效果图': 'Model family reference image',
    '主机浮点推理参考': 'Host float inference reference',
    '任务示意图': 'Task illustration',
    '尚未收录': 'Not catalogued',
    '模型列表': 'Model list',
    '加载更多': 'Load more',
    '语言模型': 'LLM',
    '机器人': 'Robotics',
    '音频': 'Audio',
    '视觉': 'Vision',
    '多模态': 'Multimodal',
    '目标检测': 'Object detection',
    '图像分类': 'Image classification',
    '行人重识别': 'Person re-identification',
    '示例源码': 'Sample source',
    '旋转框检测': 'Oriented object detection',
    '实例分割': 'Instance segmentation',
    '语义分割': 'Semantic segmentation',
    '姿态估计': 'Pose estimation',
    '手部关键点': 'Hand landmarks',
    '局部特征匹配': 'Local feature matching',
    '提示式分割': 'Promptable segmentation',
    '深度估计': 'Depth estimation',
    '目标跟踪': 'Object tracking',
    '视觉特征提取': 'Visual embeddings',
    '文字检测': 'Text detection',
    '文字识别': 'Text recognition',
    '文本生成': 'Text generation',
    '机械臂策略': 'Manipulation policies',
    '足式运动控制': 'Legged locomotion',
    '自动驾驶': 'Autonomous driving',
    '车道线检测': 'Lane detection',
    '点云分割': 'Point cloud segmentation',
    '语音识别': 'Speech recognition',
    '关键词唤醒': 'Keyword spotting',
    '图文匹配': 'Image-text similarity',
    '视觉语言模型': 'Vision-language models',
    '开放词汇检测': 'Open-vocabulary detection',
    '车牌识别': 'License plate recognition',
    '人像抠图': 'Portrait matting',
    '视频动作分类': 'Video action classification',
    '语音驱动数字人': 'Audio-driven avatar',
    '仓库记录的基准': 'Benchmarks recorded in the repository',
    '这些数字摘自仓库文档，不是本站正式发布的测量。': 'These numbers are copied from repository documents. They are not a release measurement published by this site.',
    '摘自仓库文档，不是本站正式发布的测量。': 'Copied from repository documents, not a release measurement published by this site.',
    '论文': 'Paper',
    '上游仓库': 'Upstream repository',
    '示例代码许可': 'Sample code license',
    '许可范围未声明': 'License scope unspecified',
    '记录值': 'Recorded value',
    '统计量': 'Statistic',
    '文档说明': 'Documentation note',
    '变体': 'Variant',
    '指标': 'Metric',
    '数值': 'Value',
    '条件': 'Condition',
    '来源': 'Source',
    '记录': 'Record',
    '上游': 'Upstream',
    '记录的输入': 'Recorded input',
    '转换输入': 'Conversion input',
    '转换配置': 'Conversion configs',
    '文档中的下载': 'Downloads named in the docs',
    '这些链接写在发布清单里，本站尚未把它们核验为正式制品。': 'These links are written in the release manifest. This site has not verified them as release artifacts.',
    '运行命令': 'Run commands',
    '命令来源': 'Command source',
    '示例图': 'Example image',
    '已记录变体：': 'Recorded variants: ',
    '数据待补充': 'Data pending',
    '封面待补充': 'Cover pending',
    '参数待补充': 'Properties pending',
    '基准数据待补充': 'Benchmarks pending',
    '性能、精度、模型文件和转换报告尚未纳入网页发布。': 'Performance, accuracy, model files and conversion reports are not published on the site yet.',
    '子类': ' subtasks',
    '模型导航': 'Model navigation',
    'Language / 语言': 'Language',
    '获取模型': 'Get model',
    '模型产物待发布': 'Model artifact not published yet',
    '选择芯片': 'Select chip',
    '选择尺寸': 'Select size',
    '快速上手': 'Quick start',
    '完整说明': 'Full guide',
    '下载模型': 'Download model',
    '运行推理': 'Run inference',
    '复制命令': 'Copy command',
    '请手动复制': 'Copy manually',
    '已复制': 'Copied',
    '延迟': 'Latency',
    '文件大小': 'File size',
    '选择模型类型': 'Select model type',
    '下载文件': 'Download file',
    '关闭': 'Close',
    '取消': 'Cancel',
    '模型仓库': 'Model repository',
    '性能与精度': 'Performance and accuracy',
    '目标硬件': 'Hardware',
    '模型变体': 'Model variant',
    '测试条件': 'Test conditions',
    'Runtime 并发': 'Runtime concurrency',
    '暂无性能汇总': 'No performance summary',
    '查看评测说明': 'View evaluation notes',
    '模型参数': 'Model properties',
    '模型文件': 'Model files',
    '部署模型': 'Deployment model',
    '下载': 'Download',
    '目标平台': 'Target platform',
    '开发资源': 'Developer resources',
    '运行文档': 'Runtime documentation',
    '模型转换': 'Model conversion',
    '发布清单': 'Release manifest',
    '模型许可': 'Model license',
    '查看许可说明': 'View license details',
    '未声明': 'Not declared',
    '模型参考推理结果': 'Model reference inference result',
    '相关模型': 'Related models',
    '查看全部模型': 'View all models',
    '参数量': 'Parameters',
    '部署模型大小': 'Model size',
    '浮点计算量': 'Float compute',
    '量化精度': 'Quantization precision',
    'INT8 + INT16 混合精度': 'INT8 + INT16 mixed precision',
    'INT8 + FP16 混合精度': 'INT8 + FP16 mixed precision',
    '源模型输入': 'Source input',
    '输入尺寸': 'Input size',
    '输入布局': 'Input layout',
    '预测输出': 'Prediction output',
    '关键点数': 'Keypoints',
    '掩码通道数': 'Mask channels',
    '掩码原型': 'Mask prototype',
    '解码器输入': 'Decoder input',
    '图像输入': 'Image input',
    '图像特征': 'Image features',
    '文本输入': 'Text input',
    '文本特征': 'Text features',
    'Runtime 输入': 'Runtime input',
    'Runtime 延迟': 'Runtime latency',
    '端到端延迟': 'End-to-end latency',
    '端到端吞吐量': 'E2E throughput',
    '端到端流水线条件': 'End-to-end pipeline conditions',
    '查看完整流水线条件': 'View full pipeline conditions',
    '查看浮点参考': 'View float reference',
    '前处理': 'Pre-processing',
    '后处理': 'Post-processing',
    '浮点参考': 'Float reference',
    '差距': 'Delta',
    'CPU 线程': 'CPU threads',
    '流水线': 'Pipeline',
    'Runtime 提交': 'Runtime submissions',
    '实现': 'Implementation',
    '单路': 'Single stream',
    '未写明条件': 'Condition not stated',
    '精度': 'Accuracy',
    '量化结果': 'Quantized result',
    '板端结果': 'Board result',
    '统计量': 'Statistic',
    '文档说明': 'Documentation note',
    '摘自仓库文档，不是本站正式发布的测量。': 'Copied from repository documents. Not a release measurement published by this site.',
    '编码器': 'Encoder',
    '解码器': 'Decoder',
    '预测器': 'Predictor',
    'CPU 推理': 'CPU inference',
    '跟踪更新': 'Tracker update',
    'CPU CIF': 'CPU CIF',
    '端到端': 'End-to-end',
    '未测': 'Not measured',
    '未测量': 'Not measured',
    '文本生成流程示意': 'Text generation workflow illustration',
    '文本对话示意': 'Text conversation illustration',
    '未板测': 'Board testing pending',
    '已编译 · 未板测': 'Compiled · Board testing pending',
    '板端测试尚未执行': 'Board testing has not been run',
    '首 token 延迟': 'Time to first token',
    '生成速度': 'Generation speed',
    '板端 PPL': 'On-device PPL',
    '峰值内存': 'Peak memory',
    '运行内存': 'Runtime memory',
    '官方性能基准': 'Official performance benchmark',
    '使用说明': 'Usage guide',
    '准备模型文件': 'Prepare model files',
    '下载模型并准备运行环境': 'Download model and prepare runtime',
    '下载解压后准备模型': 'Prepare the downloaded and extracted model',
    '运行文本生成': 'Run text generation',
    '运行图文理解': 'Run image and text inference',
    '运行语音识别': 'Run speech recognition',
    '音频采样率': 'Audio sample rate',
    '图像与文本': 'Image and text',
    '音频': 'Audio',
    '实时率 RTF': 'Real-time factor (RTF)',
    '转换说明': 'Conversion guide',
    '评测说明': 'Evaluation guide',
    '原始模型': 'Source model',
    '输入类型': 'Input type',
    '文本': 'Text',
    '上下文容量': 'Context capacity',
    '预填充块': 'Prefill chunk',
    '部署文件大小': 'Deployment file size',
    '视觉配套文件': 'Vision companion',
    'SDK 初始化依赖': 'Required by SDK initialization',
    '权重版本': 'Weight revision',
    '准备模型文件和 SDK 2.0 部署包后，在 S600 上运行。官方 runtime 初始化需要配套视觉 HBM，本入口只接受文本。': 'Prepare the model files and SDK 2.0 deployment package, then run on S600. The official runtime requires its vision companion during initialization; this entry accepts text only.',
    '准备模型文件和官方 Runtime 后，在 S600 上运行文本生成。': 'Prepare the model files and official runtime, then run text generation on S600.',
    '推理延迟': 'Inference latency',
    '吞吐量': 'Throughput',
    '后处理延迟': 'Post-process latency',
    '单线程': 'Single thread',
    '查看转换详情': 'View conversion details',
    '加载中…': 'Loading…',
    '概览': 'Overview',
    '逐层量化': 'Layer-wise quantization',
    '原始数据': 'Raw data',
    '总延迟': 'Total latency',
    '推导 FPS': 'Derived FPS',
    '每帧 DDR': 'DDR per frame',
    '估算延迟': 'Estimated latency',
    '估算 FPS': 'Estimated FPS',
    '估算 DDR': 'Estimated DDR',
    '延迟': 'Latency',
    '编译器估算': 'Compiler estimate',
    '板端实测': 'On-device measurement',
    '逐区间利用率': 'Per-interval utilization',
    '估算 / 实测延迟': 'Est. / Measured latency',
    '估算 / 实测 FPS': 'Est. / Measured FPS',
    'BPU 推理': 'BPU inference',
    'CPU 反量化': 'CPU dequantization',
    '合计': 'Total',
    'BPU OPs': 'BPU OPs',
    '量化节点': 'Quantized nodes',
    '最弱相似度': 'Lowest similarity',
    'BPU 核执行': 'BPU core execution',
    '任务生成': 'Task generation',
    '层': 'layers',
    '模型输入': 'Model inputs',
    '模型输出': 'Model outputs',
    '工具链': 'Toolchain',
    '节点': 'Node',
    '子图': 'Subgraph',
    '执行单元：全部': 'Execution unit: all',
    '执行单元': 'Execution unit',
    '算子：全部': 'Op type: all',
    '算子类型': 'Op type',
    '搜索节点': 'Search nodes',
    '余弦相似度': 'Cosine similarity',
    '阈值': 'Threshold',
    '数据类型': 'Data type',
    '输出级对比': 'Output-level comparison',
    'L1 距离': 'L1 distance',
    'L2 距离': 'L2 distance',
    '切比雪夫距离': 'Chebyshev distance',
    '输出': 'Output',
    '查看完整 JSON': 'View full JSON',
    '报告数据缺失': 'Report data missing',
    '暂无逐层数据': 'No layer-wise data',
  };

  const pattern = new RegExp(
    Object.keys(messages)
      .sort((a, b) => b.length - a.length)
      .map(value => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
      .join('|'),
    'g',
  );

  function english(value) {
    return String(value)
      .replace(/^COCO 目标检测模型，面向 RDK (.+) 的 INT8 (.+) 部署版本。$/, (_, platform, input) => `COCO object detection model with an INT8 ${input} deployment for RDK ${platform}.`)
      .replace(/RDK ([^·]+) 板端推理结果$/, (_, platform) => `RDK ${platform} on-device inference result`)
      .replace(/^Runtime 单路$/, 'Single Runtime stream')
      .replace(/^Runtime (\d+) 路并发$/, (_, count) => `${count} concurrent Runtime streams`)
      .replace(/^(\d+) CPU 线程$/, (_, count) => `${count} CPU threads`)
      .replace(/^(\d+) 路$/, (_, count) => `${count} streams`)
      .replace(/^(.+)：查看浮点参考$/, (_, name) => `${name}: view float reference`)
      .replace(/^(.+)对照$/, (_, name) => `${name} comparison`)
      .replace(/^查看 (.+)$/, (_, name) => `View ${name}`)
      .replace(/^(\d+) 类，共 (\d+) 个模型$/, (_, types, count) => `${types} model ${types === '1' ? 'type' : 'types'}, ${count} ${count === '1' ? 'model' : 'models'}`)
      .replace(/^共 (\d+) 个模型$/, (_, count) => `${count} ${count === '1' ? 'model' : 'models'}`)
      .replace(/^已选 (\d+) 项$/, (_, count) => `${count} selected`)
      .replace(/^已显示 (\d+) \/ (\d+) 类$/, (_, shown, total) => `${shown} of ${total} model ${total === '1' ? 'type' : 'types'} shown`)
      .replace(/^已显示 (\d+) \/ (\d+) 个模型$/, (_, shown, total) => `${shown} of ${total} models shown`)
      .replace(/^(\d+) 个尺寸$/, (_, count) => `${count} ${count === '1' ? 'size' : 'sizes'}`)
      .replace(/^(\d+) 个文件$/, (_, count) => `${count} ${count === '1' ? 'file' : 'files'}`)
      .replace(/^(\d+) 个算子$/, (_, count) => `${count} ${count === '1' ? 'op' : 'ops'}`)
      .replace(/^(\d+) 个报告$/, (_, count) => `${count} ${count === '1' ? 'report' : 'reports'}`)
      .replace(/(\d+) 线程/g, (_, count) => `${count} threads`)
      .replace(pattern, match => messages[match]);
  }

  const originals = new WeakMap();
  function localize(node, key, read, write) {
    let entries = originals.get(node);
    if (!entries) {
      entries = new Map();
      originals.set(node, entries);
    }
    const current = read();
    const previous = entries.get(key);
    const source = previous && current === previous.rendered ? previous.source : current;
    const rendered = locale === 'en' ? english(source) : source;
    if (rendered !== current) write(rendered);
    entries.set(key, { source, rendered });
  }

  function apply() {
    document.documentElement.lang = locale === 'en' ? 'en' : 'zh-CN';
    document.querySelectorAll('[data-href-zh][data-href-en]').forEach(element => {
      element.setAttribute('href', element.getAttribute(locale === 'en' ? 'data-href-en' : 'data-href-zh'));
    });
    document.querySelectorAll('[data-i18n-zh][data-i18n-en]').forEach(element => {
      const value = element.getAttribute(locale === 'en' ? 'data-i18n-en' : 'data-i18n-zh');
      if (element.textContent !== value) element.textContent = value;
      if (element.hasAttribute('title')) element.setAttribute('title', value);
    });
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
      if (node.parentElement?.closest('script, style, [data-language], [data-no-i18n], [data-i18n-zh][data-i18n-en]')) continue;
      localize(node, 'text', () => node.nodeValue, value => { node.nodeValue = value; });
    }
    document.querySelectorAll('[aria-label], [placeholder], [title], img[alt]').forEach(element => {
      if (element.closest('[data-language], [data-no-i18n], [data-i18n-zh][data-i18n-en]')) return;
      for (const attribute of ['aria-label', 'placeholder', 'title', 'alt']) {
        if (element.hasAttribute(attribute)) {
          localize(element, attribute, () => element.getAttribute(attribute), value => element.setAttribute(attribute, value));
        }
      }
    });
    document.querySelectorAll('[data-language]').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.language === locale));
    });
  }

  function setLocale(next) {
    if (next !== 'en' && next !== 'zh') return;
    locale = next;
    try {
      localStorage.setItem(storageKey, next);
    } catch {
      // The active page still switches when storage is blocked.
    }
    apply();
  }

  window.HubI18n = { apply, setLocale, english, get locale() { return locale; } };
})();
