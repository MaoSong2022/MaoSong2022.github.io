---
title: "RLVR 前沿追踪"
description: "可验证奖励强化学习（RLVR）、数学/代码 Verifier 设计、难度过滤与推理能力涌现相关论文速记。"
updatedDate: 2026-12-14
topic: "RL"
---



### 2026-12-22 | [Understanding R1-Zero-Like Training: A Critical Perspective](https://www.alphaxiv.org/abs/2503.20783)

_NUS · 2025-10 · GRPO_

- **痛点**： 探究 RL 是让模型拥有新的 reasoning 能力还是激发已有的 reasoning 能力；解决 GRPO 的 advantage estimation bias 问题
- **核心改动**： 移除了 token number normalization 来减少 length bias, 移除 std denominator 来减少 difficulty bias.
- **启发/判断**：  `[命中长期项目]` —— base model 已经有 reasoning 能力，通过合适的 chat template 即可激发，



### 2026-12-21 | [Demystifying Long Chain-of-Thought Reasoning in LLMs](https://www.alphaxiv.org/abs/2502.03373)

_CMU_· 2025-01 · Long CoT_

- **痛点**： 探究让模型产生 long cot 的原因
- **核心改动**： 通过大量实验来进行对比和消融
- **启发/判断**： `[命中长期项目]` —— SFT 并非必须，但是可以降低整体训练开销，提高训练效率；Long CoT 比 short CoT 效果更好

### 2026-12-21 | [Does Math Reasoning Improve General LLM Capabilities? Understanding Transferability of LLM Reasoning](https://www.alphaxiv.org/abs/2507.00432)

_CMU · 2025-10 · math reasoning_

- **痛点**： 探究数学推理能力的提升是真实的还是 overfitting
- **核心改动**：提出 transferability index 来评估不同模型在数学推理以外任务上的表现
- **启发/判断**： `[命中长期项目]` —— RL 的可泛化性与抗遗忘性比 SFT 更好；On-policy 效果更好；RL 对 模型的参数分布影响更小

### 2026-12-20 | [Executable Code Actions Elicit Better LLM Agents](https://www.alphaxiv.org/abs/2402.01030)

_UIUC · 2024-06 · CodeAct_

- **痛点**： 解决 tool-call 的 json format 失败率高，轮数多的问题
- **核心改动**： 将 action 定义为写代码，然后 observation 为代码执行的输出
- **启发/判断**： `[命中长期项目]` —— 是 coding agents 的早期工作

### 2026-12-20 | [ReAct: Synergizing Reasoning and Acting in Language Models](https://www.alphaxiv.org/abs/2210.03629)

_Princeton · 2023-05 · ReAct_

- **痛点**： tool-use 和 CoT 难以解决真实场景中的复杂问题
- **核心改动**： 交替进行 thinking 和 tool-use 来完成复杂任务
- **启发/判断**： `[命中长期项目]` —— agentic RL 的开山之作，为 multi-turn RL 建立了范式

### 2026-12-18 | [FlashREINFORCE: Critic-Free Single-Rollout Asynchronous RL for Agentic Language Models](https://www.alphaxiv.org/abs/2611.18627)

- **痛点**： critic-free, single-rollout, async RL
- **核心改动**： 1. global rewards mean as baseline, 2. Sequence trust region, 3. sample mean
- **启发/判断**： `[命中工作]` —— 作为 SAO 和 GRPO 的对比工作

### 2026-12-17 | [STaR: Bootstrapping Reasoning With Reasoning](https://www.alphaxiv.org/abs/2203.14465)

_Stanford · 2022-05 · CoT_

- **痛点**： 解决 LLM CoT data 不足的问题
- **核心改动**： bootstrap, 让模型自己生成 CoT, 然后过滤，再基于数据训练得到新的模型
- **启发/判断**： `[归档]` —— DAgger 的 LLM 版本

### 2026-12-17 | [Large Language Models are Zero-Shot Reasoners](https://www.alphaxiv.org/abs/2205.11916)

_University of Tokyo · 2022-05 · CoT_

- **痛点**： 解决 LLM 依赖 few-shot CoT examples 的问题
- **核心改动**： 在模型回答的开始加入 "let's think step by step"
- **启发/判断**： `[命中工作]` —— 作为 RLVR 的一个背景介绍，zero-shot CoT

### 2026-12-17 | [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://www.alphaxiv.org/abs/2201.11903)

_DeepMind · 2022-01 · CoT_

- **痛点**： 解决 LLM 解决多步推理问题能力不足的问题
- **核心改动**： 给出包含 CoT 的 few-shot examples
- **启发/判断**： `[命中工作]` —— 作为 RLVR 的一个背景介绍, few-shot CoT

### 2026-12-14 | [The Thinking Leakage in Reinforcement Learning for LLMs](https://www.alphaxiv.org/pdf/2610.14270)

- **痛点**： 解释 hybrid reasoning mode 中 non-reasoning mode 是否真的学会了高效思考
- **核心改动**： 发现 reasoning 能力存在于一个 low-dimensional subspace
- **启发/判断**： `[命中工作]` —— RL 仅改变少量参数，non-reasoning mode 可能只是 reasoning mode 的一个改写

<!--
倒序追加模板（新条目放在最顶部）：

### YYYY-MM-DD | [论文/模型名](https://arxiv.org/abs/xxxx.xxxxx)
_Affil · year-month · tag_
- **痛点**： 它想解决什么具体问题？
- **核心改动**： 最关键的一招是什么？
- **启发/判断**： `[归档]` / `[命中工作]` / `[命中长期项目]` —— 一句话记录怎么用。
-->

> 持续按时间倒序追加可验证奖励强化学习（RLVR）相关的算法改进、Verifier 构造与训练动态速记。
