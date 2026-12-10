---
title: "Async RL 前沿追踪"
description: "异步 Rollout、Staleness 控制、Off-Policy 修正（TIS / R3）与分布式 RL 训练框架速记。"
updatedDate: 2026-12-10
topic: "RL"
---

### 226-12-10 | [AsyncGRPOTrainer is stable: async RL in TRL](https://huggingface.co/spaces/trl-lib/async-grpo-stable)

- **痛点：** 正式在 TRL 中推出 async GRPO 
- **核心改动：** 分离模式
- **启发/判断**：`[命中工作]` 可以参考 blog 来撰写自己的 blog 内容



<!--
倒序追加模板（新条目放在最顶部）：

### YYYY-MM-DD | [论文/模型名](https://arxiv.org/abs/xxxx.xxxxx)
- **痛点：** 它想解决什么具体问题？
- **核心改动：** 最关键的一招是什么？
- **启发/判断：** `[归档]` / `[命中工作]` / `[命中长期项目]` —— 一句话记录怎么用。
-->

> 持续按时间倒序追加异步强化学习（Async RL）相关的算法修正、系统调度与工程实践速记。
