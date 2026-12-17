---
title: "Inference & Training Infra 前沿追踪"
description: "推理加速、显存优化、KV Cache 与分布式训练框架工程实践速记。"
updatedDate: 2026-12-04
topic: "Infra"
---

### 2026-12-15 | [A Thorough Examination of Decoding Methods in the Era of LLMs](https://www.alphaxiv.org/pdf/2402.06925)

_Tsinghua University · 2024 · inference sampling_

- **痛点：** 系统对比不同采样策略对模型表现的影响
- **核心改动：** 采样策略与任务相关，closed-ended 偏好 deterministic methods, open-ended 偏好 stochastic methods
- **启发/判断：** `[归档]` —— 可以放在 inference 采样策略中作为对比材料

<!--
倒序追加模板（新条目放在最顶部）：

### YYYY-MM-DD | [论文/模型名](https://arxiv.org/abs/xxxx.xxxxx)
- **痛点：** 它想解决什么具体问题？
- **核心改动：** 最关键的一招是什么？
- **启发/判断：** `[归档]` / `[命中工作]` / `[命中长期项目]` —— 一句话记录怎么用。
-->

> 持续按时间倒序追加推理引擎、显存优化与训练基础设施相关的论文与系统实践速记。
