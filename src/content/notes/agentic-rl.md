---
title: "Agentic RL 前沿追踪"
description: "多轮交互环境、Verifier 设计、异步 Rollout 与训练稳定性相关论文速记。"
updatedDate: 2026-12-04
topic: "RL"
---





### 2026-12-24 | [SAPO: Single-Rollout Autoregressive Policy Optimization for Agentic Reinforcement Learning](https://www.alphaxiv.org/abs/2608.19842)

_Xiamen University · 2026-10 · agentic RL · PPO_

- **痛点：** 解决 PPO 需要单独训练 value model 的问题
- **核心改动：** 让 LLM 同时作为 policy model 和 value model 来进行训练
- **启发/判断：**  `[命中长期项目]` —— agentic RL 场景下优化 PPO 的一个方法



### 2026-12-14 | [Coding2Anything: Code as an interface for generation](https://www.alphaxiv.org/pdf/2612.11844v1)

_PKU · 2026-12 · Coding_

- **痛点：** 将代码作为不同任务的一种统一表示
- **核心改动：** 将 application 分为了七个部分：SWE, web application, documents, design, audio/video, CAD/3D design, games/embody AI/simulation/Scientific workflow
- **启发/判断：** `[归档]` —— 主要是对 domain 进行了归类

### 2026-12-14 | [Maco-RL: Scaling Agent Capabilities with Mixed-Task Reinforcement Learning](https://www.alphaxiv.org/en/pdf/2611.34703)

_Huawei · 2026-11 · RL training strategy_

- **痛点：** 解决 multi-task RL 训练中的稳定性与有效性
- **核心改动：** 提出了 TBS 将 samples 分为 frontiers (无法解决), reinforcement (能解决的问题，提高 pass@k), history buffer, 保留之前的能力
- **启发/判断：** `[命中工作]` —— 如何提高 RL 效率的一种方法，mimo 的替代品

### 2026-12-14 | [RL infrastructure at Microsoft AI](https://microsoft.ai/news/rl-infrastructure-at-microsoft-ai/)

_Microsoft · 2026-11 · RL infra_

- **痛点：** [@MAI-RL-Infra] 解决 agentic RL 中的 staleness, numerical consistency, fault tolerance
- **核心改动：** 无蒸馏直接 RL, 上限更高。对于 staleness, 采用了 inference-bound 的做法。对于 numerical consistency, MoE weights 先 quantize 再 dequantize, 还使用了 kernel consistency, 包括 attention output projection, MoE expert combination, attention kernels.
- **启发/判断**：`[命中长期项目]` —— 如何做 RL 的 infra, 介绍了几个关键方向

### 2026-12-10 | [Introducing harness adapters: adapt your favorite model to your harness to improve performance and cost](https://huggingface.co/blog/harness-adapters-at-scale#introducing-harness-adapters-adapt-your-favorite-model-to-your-harness-to-improve-performance-and-cost)

- **痛点：** 解决 RL 对 multi-harness 的泛化性问题
- **核心改动：** LoRA, data filtering, async RL
- **启发/判断：** `[命中工作]` —— 做数据处理能够有效提高模型表现，如何衡量 async RL 效率，multi-LoRA merge 怎么做也是一个可优化的方向

<!--
倒序追加模板（新条目放在最顶部）：

### YYYY-MM-DD | [论文/模型名](https://arxiv.org/abs/xxxx.xxxxx)

_Affil · publish-data · tag_

- **痛点：** 它想解决什么具体问题？
- **核心改动：** 最关键的一招是什么？
- **启发/判断：** `[归档]` / `[命中工作]` / `[命中长期项目]` —— 一句话记录怎么用。
-->

> 持续按时间倒序追加 Agentic RL 方向的论文粗读与工程观察；当同一子方向积累足够案例或命中手头项目时，再沉淀为主站深度长文。
