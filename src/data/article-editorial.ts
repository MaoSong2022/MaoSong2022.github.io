/** Editorial purpose and reading readiness are intentionally separate. */
export const CONTENT_TYPES = {
  learning: {
    label: "Learning Notes & Tutorials",
    shortLabel: "Learning Notes",
    description: "数学、算法与训练系统的基础教程和学习笔记。",
    seoTitle: "LLM 基础教程与学习笔记：数学、算法与分布式训练系统",
    seoDescription: "系统梳理大语言模型所需的数学基础、Transformer 架构、强化学习（RL4LLM）、资源计算与分布式并行训练教程，建立可复用的技术心智模型。",
  },
  reports: {
    label: "Technical Reports",
    shortLabel: "Technical Reports",
    description: "大模型技术报告阅读笔记，关注架构与训练细节。",
    seoTitle: "大模型技术报告阅读笔记：DeepSeek、Qwen、Kimi 与 Gemma",
    seoDescription: "系统梳理 DeepSeek、Qwen、Kimi、LLaMA、Gemma、GLM、Gemini 等主流大语言模型与多模态模型技术报告，深入拆解架构设计、预训练与后训练配方。",
  },
  topics: {
    label: "Topic Overviews",
    shortLabel: "Topic Overviews",
    description: "按技术方向整理的专题综述，关注核心工作与演进脉络。",
    seoTitle: "LLM 核心技术专题综述：Attention、MoE、长上下文与强化学习",
    seoDescription: "围绕 Attention 机制、MoE 架构、长上下文、优化器、RLHF/策略优化、On-Policy Distillation、推理加速与多模态大模型等核心方向梳理技术演进。",
  },
  analysis: {
    label: "Deep Dives",
    shortLabel: "Deep Dives",
    description: "具体技术问题的深入推导与分析。",
    seoTitle: "LLM 深度推导与专题剖析：KL 散度、训推不一致与数学原理解析",
    seoDescription: "问题驱动的深度数学推导与对比分析，聚焦 KL 散度估计、训练与推理不一致（Train-Inference Mismatch）及随机游走等容易被忽略的原理细节。",
  },
} as const;

export const COMPLETION = {
  complete: { label: "Ready to Read", description: "当前覆盖范围完整、逻辑连贯，适合从头到尾系统阅读。" },
  growing: { label: "In Progress", description: "已包含核心内容与主要章节，部分推导、实验或章节仍在持续补充。" },
  outline: { label: "Outline", description: "处于大纲、资料汇总或早期笔记阶段，供快速查阅方向。" },
} as const;

export type ContentType = keyof typeof CONTENT_TYPES;
export type Completion = keyof typeof COMPLETION;
export type Editorial = {
  contentType: ContentType;
  completion: Completion;
  /** Explicit order within a homepage section; never inferred from recency. */
  featuredOrder?: number;
  summary?: string;
};

const learning = (completion: Completion = "growing"): Editorial => ({ contentType: "learning", completion });
const report = (completion: Completion = "growing"): Editorial => ({ contentType: "reports", completion });
const topic = (completion: Completion = "growing"): Editorial => ({ contentType: "topics", completion });

export const ARTICLE_EDITORIAL: Record<string, Editorial> = {
  math: learning(),
  tokenizer: { ...learning("complete"), featuredOrder: 3, summary: "从文本到 token：理解分词方法，以及词表与编码的基本取舍。" },
  transformer: { ...learning("complete"), summary: "以现代 Decoder-only 架构为蓝本，从残差流、核心模块最小基线、KV Cache 到宏观设计，串起全站 LLM 架构专题。" },
  rl4llm: { ...learning("complete"), featuredOrder: 1, summary: "从强化学习基础到大模型训练，串起价值估计、策略优化与关键推导。" },
  "llm-resource-computation": { ...learning("complete"), featuredOrder: 2, summary: "理解大模型参数量、计算量与显存开销，建立训练资源估算的基础。" },
  parallelism: learning(),
  "gpu-tpu": learning(),
  "performance-and-scalability": learning(),
  "deep-learning": learning("outline"),
  deepseek: report(),
  qwen: report(),
  kimi: report(),
  nemotron: report(),
  composer: report(),
  glm: report(),
  minimax: report(),
  mistral: report(),
  olmo: report("outline"),
  "qwen-vl": report("outline"),
  internvl: report("outline"),
  "keye-vl": report(),
  mimo: report(),
  llama: report(),
  gemma: report(),
  step: report("outline"),
  gemini: report(),
  gpt: report(),
  minicpm: report("outline"),
  "kat-coder": report(),
  apertus: report(),
  mai: report(),
  "tech-reports-2026-q4": report(),
  "deepseek-r1": report("outline"),
  attention: topic(),
  "linear-attention": topic(),
  "hybrid-attention": topic("outline"),
  "long-context": topic(),
  moe: topic(),
  "on-policy-distillation": topic(),
  "policy-optimization": topic(),
  inference: topic(),
  mllm: topic(),
  "visual-foundation-model": topic(),
  optimizer: topic(),
  "position-encoding": topic(),
  "flash-attention": topic(),
  "scaling-law": topic(),
  rlhf: topic(),
  rlvr: topic("outline"),
  "agentic-rl": topic(),
  "async-rl": topic(),
  "low-precision": topic("outline"),
  "unified-mllm": topic("outline"),
  "kl-divergence": { contentType: "analysis", completion: "growing", featuredOrder: 1, summary: "围绕 KL 散度的估计与优化展开推导，辨析不同形式的含义和适用条件。" },
  "train-inference-mismatch": { contentType: "analysis", completion: "growing", featuredOrder: 2, summary: "分析训练与推理不一致如何影响策略优化，梳理误差来源与修正思路。" },
  "random-walk": { contentType: "analysis", completion: "complete", summary: "从一维到高维随机游走：通过 Green 函数、局部中心极限定理与 Pólya 定理推导常返性与回家概率。" },
};

export const collectionHref = (type: ContentType) => `/blog/collections/${type}/`;
