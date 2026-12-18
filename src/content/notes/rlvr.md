---
title: "RLVR 前沿追踪"
description: "可验证奖励强化学习（RLVR）、数学/代码 Verifier 设计、难度过滤与推理能力涌现相关论文速记。"
updatedDate: 2026-12-14
topic: "RL"
---



### 2026-12-DD18| [FlashREINFORCE: Critic-Free Single-Rollout Asynchronous RL for Agentic Language Models](https://www.alphaxiv.org/abs/2611.18627)

- **痛点：** critic-free, single-rollout, async RL
- **核心改动：** 1. global rewards mean as baseline, 2. Sequence trust region, 3. sample mean
- **启发/判断： `[命中工作]` —— 作为 SAO 和 GRPO 的对比工作



### 2026-12-14 | [The Thinking Leakage in Reinforcement Learning for LLMs](https://www.alphaxiv.org/pdf/2610.14270)

- **痛点：** 解释 hybrid reasoning mode 中 non-reasoning mode 是否真的学会了高效思考
- **核心改动：** 发现 reasoning 能力存在于一个 low-dimensional subspace
- **启发/判断**： `[命中工作]`  —— RL 仅改变少量参数，non-reasoning mode 可能只是 reasoning mode 的一个改写



<!--
倒序追加模板（新条目放在最顶部）：

### YYYY-MM-DD | [论文/模型名](https://arxiv.org/abs/xxxx.xxxxx)
- **痛点：** 它想解决什么具体问题？
- **核心改动：** 最关键的一招是什么？
- **启发/判断：** `[归档]` / `[命中工作]` / `[命中长期项目]` —— 一句话记录怎么用。
-->

> 持续按时间倒序追加可验证奖励强化学习（RLVR）相关的算法改进、Verifier 构造与训练动态速记。
