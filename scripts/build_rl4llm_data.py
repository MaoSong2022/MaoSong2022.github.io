#!/usr/bin/env python3
"""Extract compact, pre-aggregated JSON datasets for RL4LLM D3 interactive embeds."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

SRC_DIR = Path("/Users/maosong1/Downloads/rl4llm/blog_results")
DATA_JSON = SRC_DIR / "data" / "blog_metrics.json"
BLOG_MD = SRC_DIR / "BLOG_RESULTS.md"
OUT_DIR = Path("/Users/maosong1/MaoSong2022.github.io/src/assets/data/rl4llm")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def r3(v: float | None) -> float | None:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    return round(float(v), 4)


def r2(v: float | None) -> float | None:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    return round(float(v), 2)


def mean_vals(xs: list[float]) -> float:
    clean = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(clean) / len(clean) if clean else float("nan")


def std_vals(xs: list[float], ddof: int = 0) -> float:
    clean = [x for x in xs if x is not None and not math.isnan(x)]
    n = len(clean)
    if n <= ddof:
        return 0.0
    m = sum(clean) / n
    return math.sqrt(sum((x - m) ** 2 for x in clean) / (n - ddof))


def interp_linear(grid: list[float], xp: list[float], fp: list[float]) -> list[float]:
    res = []
    n = len(xp)
    for g in grid:
        if g <= xp[0]:
            res.append(fp[0])
        elif g >= xp[-1]:
            res.append(fp[-1])
        else:
            lo, hi = 0, n - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if xp[mid] <= g:
                    lo = mid
                else:
                    hi = mid
            t = (g - xp[lo]) / (xp[hi] - xp[lo]) if xp[hi] != xp[lo] else 0.0
            res.append(fp[lo] + t * (fp[hi] - fp[lo]))
    return res


def smooth(y: list[float], w: int = 9) -> list[float]:
    n = len(y)
    if n < w:
        return list(y)
    pad = w // 2
    yp = [y[0]] * pad + list(y) + [y[-1]] * pad
    return [sum(yp[i : i + w]) / w for i in range(n)]


def agg_curve(curves: dict, run_names: list[str], y_key: str, x_key: str = "steps"):
    xs_list, ys_list = [], []
    for rn in run_names:
        if rn not in curves:
            continue
        c = curves[rn]
        if y_key.startswith("dev_"):
            xs = [float(v) for v in c["dev_steps"]]
            ys = [float(v) for v in c[y_key]]
            if x_key == "cum_gpuh":
                step_to_g = dict(zip(c["steps"], c["cum_gpuh"]))
                xs = [float(step_to_g.get(int(s), float("nan"))) for s in c["dev_steps"]]
        else:
            xs = [float(v) for v in c[x_key]]
            ys = [float("nan") if v is None else float(v) for v in c[y_key]]
        if xs:
            xs_list.append(xs)
            ys_list.append(ys)
    if not xs_list:
        return [], [], []
    if x_key == "cum_gpuh":
        max_x = min(x[-1] for x in xs_list)
        grid = [max_x * i / 49.0 for i in range(50)]
        interp = [interp_linear(grid, x, y) for x, y in zip(xs_list, ys_list)]
        means = [mean_vals([row[i] for row in interp]) for i in range(50)]
        stds = [std_vals([row[i] for row in interp], ddof=0) for i in range(50)]
        return grid, means, stds
    min_len = min(len(y) for y in ys_list)
    x_ref = xs_list[0][:min_len]
    means = [mean_vals([row[i] for row in ys_list]) for i in range(min_len)]
    stds = [std_vals([row[i] for row in ys_list], ddof=0) for i in range(min_len)]
    return x_ref, means, stds


def save_json(name: str, obj: Any) -> None:
    p = OUT_DIR / name
    p.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))
    print(f"Wrote {p.name} ({p.stat().st_size / 1024:.1f} KB)")


def parse_e7_ci_from_md() -> dict[str, tuple[float, float, float]]:
    """Parse exact paired bootstrap 95% CIs from BLOG_RESULTS.md."""
    text = BLOG_MD.read_text()
    ci_map: dict[str, tuple[float, float, float]] = {}
    arm_alias = {
        "A1": "E7_A1",
        "A2": "E7_A2",
        "RFPP_G1": "E7_RFPP_G1",
        "N1": "E7_N1",
        "N2": "E7_N2",
        "C1": "E7_C1",
        "C2": "E7_C2",
        "C2u2": "E7_C2u2",
        "C3_0.05": "E7_C3_0.05",
        "A1N1": "E7_A1N1",
        "N1C1": "E7_N1C1",
        "R_dr": "E7_R_dr",
        "A1N1C2": "E7_A1N1C2",
        "R_cispo": "E7_R_cispo",
    }
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) < 6:
            continue
        raw_arm = parts[1].replace("**", "").strip("` ")
        if raw_arm not in arm_alias:
            continue
        delta_cell = parts[5].replace("**", "").replace("\\*", "").replace("*", "").strip()
        m = re.match(r"([+-]?\d+\.?\d*)\s*\[\s*([+-]?\d+\.?\d*)\s*,\s*([+-]?\d+\.?\d*)\s*\]", delta_cell)
        if m:
            ci_map[arm_alias[raw_arm]] = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    return ci_map


def build_e1(bundle: dict) -> None:
    e1 = bundle["e1"]
    ks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    model_meta = [
        ("Base_4B", "Base 4B", "4B", True, "#475569"),
        ("M_E6_G0_s0_poolB", "4B GRPO (G0)", "4B", False, "#2563eb"),
        ("M_E5_PPO4_MC_W20_s0_poolB", "4B PPO (MC+W20)", "4B", False, "#0d9488"),
        ("M_E7_A1N1_s0_poolB", "4B GRPO+A1N1", "4B", False, "#7c3aed"),
        ("Base_1p7B", "Base 1.7B", "1.7B", True, "#94a3b8"),
        ("S_E6_G0_s0_poolB", "1.7B GRPO (G0)", "1.7B", False, "#ea580c"),
        ("S_E5_PPO4_MC_W20_s0_poolB", "1.7B PPO (MC+W20)", "1.7B", False, "#0284c7"),
        ("S_E7_N1_s0_poolB", "1.7B N1 (token-mean)", "1.7B", False, "#16a34a"),
        ("S_E7_A1N1C2_s0_poolB", "1.7B A1+N1+CISPO", "1.7B", False, "#9333ea"),
        ("S_E7_C3_0.05_s0_poolB", "1.7B DPPO-TV (C3)", "1.7B", False, "#dc2626"),
    ]
    bkeys = ["p_eq_0", "p_0_to_0.1", "p_0.1_to_0.5", "p_0.5_to_0.9", "p_0.9_to_1", "p_eq_1"]
    blabels = ["p=0 (unsolved)", "(0, 0.1]", "(0.1, 0.5]", "(0.5, 0.9)", "[0.9, 1)", "p=1 (256/256)"]

    models = []
    for key, label, scale, is_base, color in model_meta:
        m = e1[key]
        models.append({
            "key": key,
            "label": label,
            "scale": scale,
            "is_base": is_base,
            "color": color,
            "math500": [r2(m["metrics"]["math500"][f"pass@{k}"] * 100) for k in ks],
            "aime_all": [r2(m["metrics"]["aime_all"][f"pass@{k}"] * 100) for k in ks],
            "math500_solved": int(round(m["metrics"]["math500"]["pass@256"] * 500)),
            "aime_solved": int(round(m["metrics"]["aime_all"]["pass@256"] * 90)),
            "buckets_math500": [r2(m["buckets_math500"][bk] * 100) for bk in bkeys],
            "buckets_aime": [r2(m["buckets_aime"][bk] * 100) for bk in bkeys],
        })

    def calc_transitions(rl_key: str, base_key: str, field: str):
        p_rl = e1[rl_key][field]
        p_bs = e1[base_key][field]
        gained = sum(1 for a, b in zip(p_bs, p_rl) if a == 0 and b > 0)
        lost = sum(1 for a, b in zip(p_bs, p_rl) if a > 0 and b == 0)
        return gained, lost, gained - lost

    trans_specs = [
        ("4B PPO-MC", "MATH-500", "M_E5_PPO4_MC_W20_s0_poolB", "Base_4B", "phat_math500"),
        ("4B GRPO", "MATH-500", "M_E6_G0_s0_poolB", "Base_4B", "phat_math500"),
        ("4B GRPO+A1N1", "MATH-500", "M_E7_A1N1_s0_poolB", "Base_4B", "phat_math500"),
        ("4B PPO-MC", "AIME-90", "M_E5_PPO4_MC_W20_s0_poolB", "Base_4B", "phat_aime"),
        ("4B GRPO", "AIME-90", "M_E6_G0_s0_poolB", "Base_4B", "phat_aime"),
        ("1.7B GRPO", "MATH-500", "S_E6_G0_s0_poolB", "Base_1p7B", "phat_math500"),
        ("1.7B GRPO", "AIME-90", "S_E6_G0_s0_poolB", "Base_1p7B", "phat_aime"),
        ("1.7B DPPO-TV", "MATH-500", "S_E7_C3_0.05_s0_poolB", "Base_1p7B", "phat_math500"),
        ("1.7B DPPO-TV", "AIME-90", "S_E7_C3_0.05_s0_poolB", "Base_1p7B", "phat_aime"),
    ]
    transitions = []
    for lbl, ds, rl_k, bs_k, fld in trans_specs:
        g, l, net = calc_transitions(rl_k, bs_k, fld)
        transitions.append({"label": lbl, "dataset": ds, "gained": g, "lost": l, "net": net})

    save_json("e1.json", {"ks": ks, "bucket_labels": blabels, "models": models, "transitions": transitions})


def build_e2(bundle: dict) -> None:
    rows = bundle["probes"]["e2b_depth/e2b_depth_overestimation"]
    cleaned = [
        {
            "V": int(r["V"]),
            "T": int(r["T"]),
            "sigma": float(r["sigma"]),
            "q_unclipped": r3(r["q_unclipped_bias_mean"]),
            "q_clipped": r3(r["q_clipped01_bias_mean"]),
            "double_q": r3(r["double_q_unclipped_bias_mean"]),
            "asymp": r3(r["asymp_T_sigma_sqrt_2lnV"]),
        }
        for r in rows
    ]
    save_json("e2.json", {
        "vocabs": sorted(set(r["V"] for r in cleaned)),
        "horizons": sorted(set(r["T"] for r in cleaned)),
        "sigmas": sorted(set(r["sigma"] for r in cleaned)),
        "rows": cleaned,
    })


def build_e3(bundle: dict) -> None:
    p_base = bundle["probes"]["e3a_step0_base/e3a_grad_variance"]
    p_gae = bundle["probes"]["e3a_gae95_step300/e3a_grad_variance"]
    p_mc = bundle["probes"]["e3a_ppo4_mc_w20_step300/e3a_grad_variance"]
    curves = bundle["curves"]

    def get_row(pd, B, est):
        return pd["results"].get(str(B), {}).get(est)

    ckpts = [
        {"id": "step0", "label": "Step 0 Base", "acc": 19.70, "probe": p_base},
        {"id": "gae95", "label": "GAE95 Step 300", "acc": 51.09, "probe": p_gae},
        {"id": "ppomc", "label": "PPO-MC Step 300", "acc": 58.82, "probe": p_mc},
    ]
    ests = ["raw", "ema", "loo", "critic_v", "gae_0.95"]
    regimes = []
    for c in ckpts:
        vals = {}
        for e in ests:
            r = get_row(c["probe"], 256, e)
            if r:
                vals[e] = {
                    "var_ratio": r3(r["var_ratio_vs_raw"]),
                    "tr_cov": r3(r["tr_cov"]),
                    "cos": r3(r.get("cos_to_ref")),
                }
        regimes.append({"id": c["id"], "label": c["label"], "acc": c["acc"], "estimators": vals})

    Bs = [8, 32, 128, 256]
    scaling = {}
    for e in ests:
        pts = []
        for B in Bs:
            r = get_row(p_mc, B, e)
            if r:
                pts.append({"B": B, "tr_cov": r3(r["tr_cov"]), "var_ratio": r3(r["var_ratio_vs_raw"])})
        scaling[e] = pts

    train_curves = []
    for arm, label, color, final_m, final_sd in [
        ("E3_Raw4", "Raw R (no baseline)", "#64748b", 63.2, 0.9),
        ("E3_EMA4", "EMA (global baseline)", "#2563eb", 65.5, 0.5),
        ("E3_LOO4", "LOO (prompt baseline)", "#0d9488", 66.1, 0.3),
    ]:
        rns = [f"S_{arm}_s{s}_poolB" for s in [0, 1, 2]]
        xs, mean, std = agg_curve(curves, rns, "dev_math")
        train_curves.append({
            "arm": arm,
            "label": label,
            "color": color,
            "final_mean": final_m,
            "final_sd": final_sd,
            "points": [{"step": int(x), "mean": r2(m * 100), "std": r2(s * 100)} for x, m, s in zip(xs, mean, std)],
        })

    save_json("e3.json", {"regimes": regimes, "batch_scaling": scaling, "curves": train_curves})


def build_e4(bundle: dict) -> None:
    curves = bundle["curves"]
    cal_gae = bundle["probes"]["e4_gae95_step300/e4a_calibration"]
    cal_mc = bundle["probes"]["e4_ppo4_mc_w20_step300/e4a_calibration"]
    e4c = bundle["e4c"]

    cfgs = [
        ("E4_TD0", ["S_E4_TD0_s0_poolB", "S_E4_TD0_s1_poolB", "S_E4_TD0_s2_poolB"], "TD0 (λ=0, 0.0%)", "#dc2626", "dashed"),
        ("E4_GAE90", ["S_E4_GAE90_s0_poolB"], "GAE90 (λ=0.90, 15.9%)", "#7c3aed", "dashed"),
        ("E4_GAE95", ["S_E4_GAE95_s0_poolB", "S_E4_GAE95_s1_poolB", "S_E4_GAE95_s2_poolB"], "GAE95 (λ=0.95, 45.8%)", "#ea580c", "solid"),
        ("E4_Warm20", ["S_E4_Warm20_s0_poolB"], "Warm20 (λ=0.95+W20, 54.3%)", "#d97706", "dashdot"),
        ("E4_MC", ["S_E4_MC_s0_poolB"], "MC (λ=1.0, K=1, 64.8%)", "#2563eb", "solid"),
        ("E5_PPO4_MC_W20", ["S_E5_PPO4_MC_W20_s0_poolB", "S_E5_PPO4_MC_W20_s1_poolB", "S_E5_PPO4_MC_W20_s2_poolB"], "PPO4+MC+W20 (66.5%)", "#0d9488", "solid"),
    ]
    lambda_curves = []
    for arm, rns, label, color, style in cfgs:
        xs, mean, std = agg_curve(curves, rns, "dev_math")
        lambda_curves.append({
            "arm": arm,
            "label": label,
            "color": color,
            "style": style,
            "n_seeds": len(rns),
            "points": [{"step": int(x), "mean": r2(m * 100), "std": r2(s * 100)} for x, m, s in zip(xs, mean, std)],
        })

    cal_buckets = []
    for bg, bm in zip(cal_gae["buckets"], cal_mc["buckets"]):
        cal_buckets.append({
            "bucket": bg["bucket"],
            "gae95_ev": r3(bg["explained_var"]),
            "gae95_mse": r3(bg.get("mse")),
            "mc_ev": r3(bm["explained_var"]),
            "mc_mse": r3(bm.get("mse")),
        })

    deciles = [i * 10 - 5 for i in range(1, 11)]
    credit = {
        "deciles": deciles,
        "gae95": {
            "right_v": [r3(v) for v in e4c["gae95"]["decile_right_v_mean"]],
            "wrong_v": [r3(v) for v in e4c["gae95"]["decile_wrong_v_mean"]],
            "right_td": [r3(v) for v in e4c["gae95"]["decile_right_td_mean"]],
            "wrong_td": [r3(v) for v in e4c["gae95"]["decile_wrong_td_mean"]],
        },
        "ppo_mc": {
            "right_v": [r3(v) for v in e4c["ppo4_mc_w20"]["decile_right_v_mean"]],
            "wrong_v": [r3(v) for v in e4c["ppo4_mc_w20"]["decile_wrong_v_mean"]],
            "right_td": [r3(v) for v in e4c["ppo4_mc_w20"]["decile_right_td_mean"]],
            "wrong_td": [r3(v) for v in e4c["ppo4_mc_w20"]["decile_wrong_td_mean"]],
        },
    }

    save_json("e4.json", {
        "lambda_curves": lambda_curves,
        "calibration": {
            "gae95_overall_ev": r3(cal_gae["overall_ev"]),
            "gae95_r": r3(cal_gae.get("overall_pearson_r")),
            "mc_overall_ev": r3(cal_mc["overall_ev"]),
            "mc_r": r3(cal_mc.get("overall_pearson_r")),
            "buckets": cal_buckets,
        },
        "credit": credit,
    })


def build_e5(bundle: dict) -> None:
    recs = bundle["run_records"]
    e5b = bundle["probes"]["e5b_gae95_step300/e5b_surrogate_vs_true"]

    def arm_stat(tier: str, arm: str):
        sub = [r for r in recs if r["tier"] == tier and r["arm"] == arm]
        vals = [r["math500_avg16"] for r in sub]
        lens = [r["avg_len"] for r in sub]
        return (
            r2(mean_vals(vals)),
            r2(std_vals(vals, ddof=1)) if len(vals) > 1 else 0.0,
            int(round(mean_vals(lens))),
            len(sub),
        )

    ks = [1, 4, 8, 16]
    is_arms = ["E4_GAE95", "E5_IS4", "E5_IS8", "E5_IS16"]
    ppo_arms = ["E4_GAE95", "E5_PPO4", "E5_PPO8", "E5_PPO16"]
    is_notes = [
        "On-policy GAE95 基线",
        "1 seed 归零，1 seed 跌至 15.9%",
        "熵爆 (1.71) + 长度打满 3045 崩溃",
        "1-token 空输出彻底塌缩",
    ]
    ppo_notes = [
        "On-policy GAE95 基线",
        "PPO Clip 稳住训练（受限于 λ=0.95）",
        "K=8 时 PPO Clip 仍扛住不崩",
        "K=16 超过信赖域极限，长度打满 3071 塌缩",
    ]

    k_sweep = {
        "ks": ks,
        "unclipped_is": [
            {"k": k, "mean": m, "sd": sd, "avg_len": l, "n": n, "note": note}
            for k, (m, sd, l, n), note in zip(ks, [arm_stat("S", a) for a in is_arms], is_notes)
        ],
        "ppo_clip": [
            {"k": k, "mean": m, "sd": sd, "avg_len": l, "n": n, "note": note}
            for k, (m, sd, l, n), note in zip(ks, [arm_stat("S", a) for a in ppo_arms], ppo_notes)
        ],
        "ppo_mc_w20": dict(zip(["mean", "sd", "avg_len", "n"], arm_stat("S", "E5_PPO4_MC_W20"))) | {"k": 4, "note": "λ=1.0 + Warmup20 完全释放 PPO 潜力"},
    }

    surrogate = {
        "unclipped_is": [
            {
                "step": int(r["step"]),
                "delta_J": r2(r["delta_J"] * 100),
                "delta_L": r2(r["delta_L_seq_sum"] * 100),
                "kl_1e3": r3(r["approx_kl_k3"] * 1e3),
            }
            for r in e5b["unclipped_is"]
        ],
        "ppo_clip": [
            {
                "step": int(r["step"]),
                "delta_J": r2(r["delta_J"] * 100),
                "delta_L": r2(r["delta_L_seq_sum"] * 100),
                "kl_1e3": r3(r["approx_kl_k3"] * 1e3),
            }
            for r in e5b["ppo_clip_0.2"]
        ],
    }

    kl_specs = [
        ("PPO β=0", "PPO", "E5_PPO4", "#2563eb", "基线"),
        ("PPO Loss .01", "PPO", "E5_P_loss_0.01", "#d97706", "略伤精度、压缩长度"),
        ("PPO Rew .01", "PPO", "E5_P_reward_0.01", "#dc2626", "立刻崩成 1-token 空输出"),
        ("GRPO β=0", "GRPO", "E6_G0", "#0d9488", "可验证数学任务最优"),
        ("GRPO Loss .001", "GRPO", "E6_G_loss_0.001", "#16a34a", "与 β=0 统计无差异"),
        ("GRPO Loss .04", "GRPO", "E6_G_loss_0.04", "#7c3aed", "DeepSeekMath 原值，显著拖垮 7.3 pp"),
    ]
    kl_placement = []
    for label, algo, arm, color, note in kl_specs:
        m, sd, l, n = arm_stat("S", arm)
        kl_placement.append({"label": label, "algo": algo, "arm": arm, "color": color, "mean": m, "sd": sd, "avg_len": l, "note": note})

    save_json("e5.json", {"k_sweep": k_sweep, "surrogate": surrogate, "kl_placement": kl_placement})


def build_e6(bundle: dict) -> None:
    curves = bundle["curves"]
    recs = bundle["run_records"]

    def build_tier_curves(specs):
        out = []
        for rns, label, color, style in specs:
            xs_g, m_g, s_g = agg_curve(curves, rns, "dev_math", x_key="cum_gpuh")
            xs_s, m_s, s_s = agg_curve(curves, rns, "dev_math", x_key="steps")
            out.append({
                "label": label,
                "color": color,
                "style": style,
                "by_gpuh": [{"x": r2(x), "mean": r2(m * 100), "std": r2(s * 100)} for x, m, s in zip(xs_g, m_g, s_g)],
                "by_step": [{"x": int(x), "mean": r2(m * 100), "std": r2(s * 100)} for x, m, s in zip(xs_s, m_s, s_s)],
            })
        return out

    tier_s = build_tier_curves([
        (["S_E6_G0_s0_poolB", "S_E6_G0_s1_poolB", "S_E6_G0_s2_poolB"], "GRPO G0 (67.0%, 6.7 GPU·h)", "#0d9488", "solid"),
        (["S_E5_PPO4_MC_W20_s0_poolB", "S_E5_PPO4_MC_W20_s1_poolB", "S_E5_PPO4_MC_W20_s2_poolB"], "PPO4 MC+W20 (66.5%, 8.8 GPU·h)", "#2563eb", "solid"),
        (["S_E5_PPO4_s0_poolB", "S_E5_PPO4_s1_poolB", "S_E5_PPO4_s2_poolB"], "PPO4 GAE95 (41.8%, 5.8 GPU·h)", "#ea580c", "dashed"),
        (["S_E6_PPO4G8_s0_poolB", "S_E6_PPO4G8_s1_poolB", "S_E6_PPO4G8_s2_poolB"], "PPO4 G=8 GAE95 (43.4%, 9.3 GPU·h)", "#dc2626", "dotted"),
    ])
    tier_m = build_tier_curves([
        (["M_E6_G0_s0_poolB"], "4B GRPO G0 (78.7%, 17.1 GPU·h)", "#0d9488", "solid"),
        (["M_E7_A1N1_s0_poolB"], "4B GRPO+A1N1 (78.5%, 15.4 GPU·h)", "#7c3aed", "dashdot"),
        (["M_E5_PPO4_MC_W20_s0_poolB"], "4B PPO4 MC+W20 (78.4%, 19.6 GPU·h)", "#2563eb", "solid"),
        (["M_E5_PPO4_s0_poolB"], "4B PPO4 GAE95 (66.7%, 16.7 GPU·h)", "#ea580c", "dashed"),
    ])

    def mean_sys(rns):
        ss = [next(r for r in recs if r["run_name"] == rn)["sys"] for rn in rns]
        keys = ["gen_s", "old_log_prob_s", "update_actor_s", "critic_total_s", "update_weights_s", "other_s", "actor_mem_alloc_gb", "actor_mem_res_gb", "step_s_clean_mean", "gpu_hours_step_sum"]
        return {k: r2(mean_vals([s[k] for s in ss])) for k in keys}

    profiles = [
        {"label": "1.7B GRPO", "scale": "1.7B", **mean_sys(["S_E6_G0_s0_poolB", "S_E6_G0_s1_poolB", "S_E6_G0_s2_poolB"])},
        {"label": "1.7B PPO-MC", "scale": "1.7B", **mean_sys(["S_E5_PPO4_MC_W20_s0_poolB", "S_E5_PPO4_MC_W20_s1_poolB", "S_E5_PPO4_MC_W20_s2_poolB"])},
        {"label": "4B GRPO", "scale": "4B", **mean_sys(["M_E6_G0_s0_poolB"])},
        {"label": "4B PPO-MC", "scale": "4B", **mean_sys(["M_E5_PPO4_MC_W20_s0_poolB"])},
    ]

    group_specs = [
        (2, ["S_E6_Group2_s0_poolB"]),
        (4, ["S_E6_Group4_s0_poolB"]),
        (8, ["S_E6_G0_s0_poolB", "S_E6_G0_s1_poolB", "S_E6_G0_s2_poolB"]),
        (16, ["S_E6_Group16_s0_poolB"]),
    ]
    group_sweep = []
    for g, rns in group_specs:
        sub = [next(r for r in recs if r["run_name"] == rn) for rn in rns]
        group_sweep.append({
            "G": g,
            "prompts": 512 // g,
            "all_zero": r2(mean_vals([r["sys"]["all_zero_group_mean"] * 100 for r in sub])),
            "all_one": r2(mean_vals([r["sys"]["all_one_group_mean"] * 100 for r in sub])),
            "math500": r2(mean_vals([r["math500_avg16"] for r in sub])),
            "amc23": r2(mean_vals([r["amc23_avg16"] for r in sub])),
            "aime_avg": r2(mean_vals([(r["aime24_avg16"] + r["aime25_avg16"] + r["aime26_avg16"]) / 3.0 for r in sub])),
            "gpuh": r2(mean_vals([r["sys"]["gpu_hours_step_sum"] for r in sub])),
        })

    save_json("e6.json", {"tier_s": tier_s, "tier_m": tier_m, "profiles": profiles, "group_sweep": group_sweep})


def build_e7(bundle: dict) -> None:
    recs = bundle["run_records"]
    curves = bundle["curves"]
    ci_map = parse_e7_ci_from_md()

    g0_sub = [r for r in recs if r["tier"] == "S" and r["arm"] == "E6_G0"]
    g0_base = {
        "math500_avg16": r2(mean_vals([r["math500_avg16"] for r in g0_sub])),
        "aime_avg": r2(mean_vals([(r["aime24_avg16"] + r["aime25_avg16"] + r["aime26_avg16"]) / 3.0 for r in g0_sub])),
        "amc23": r2(mean_vals([r["amc23_avg16"] for r in g0_sub])),
    }

    items_spec = [
        ("E7_A1", "A1: No Std Norm (3s)", "Advantage", "#2563eb", "去掉 σ_G (Dr.GRPO adv)"),
        ("E7_A2", "A2: RLOO Adv", "Advantage", "#2563eb", "RLOO 留一基线 (G/(G-1) 缩放)"),
        ("E7_RFPP_G1", "RFPP (G=1, global norm)", "Advantage", "#2563eb", "REINFORCE++ 全局归一，无需组采样"),
        ("E7_N1", "N1: Token-Mean (3s)", "Length Norm", "#0d9488", "DAPO 词元级均值，消除长错答偏置"),
        ("E7_N2", "N2: Fixed L_max (Dr.GRPO)", "Length Norm", "#0d9488", "固定分母 ÷ L_max，AIME 三年均值全场最高"),
        ("E7_C1", "C1: Clip-Higher 0.28 (3s)", "Trust Region", "#ea580c", "单开 ε_high=0.28，无 Dynamic Sampling 致熵膨胀"),
        ("E7_C2", "C2: CISPO ε=0.2 (3s)", "Trust Region", "#ea580c", "截断 IS 权重保留梯度，熵稳在 0.088"),
        ("E7_C2u2", "C2u2: CISPO upper=2.0", "Trust Region", "#ea580c", "CISPO 放宽上界至 2.0，显著 +1.4 pp"),
        ("E7_C3_0.05", "C3: DPPO-TV δ=0.05", "Trust Region", "#ea580c", "TV 散度信赖域，双基准 pass@256 净扩张"),
        ("E7_A1N1", "A1+N1 (3s)", "Recipes", "#7c3aed", "去 σ_G + token-mean，截断率压至 1.41%"),
        ("E7_N1C1", "N1+C1", "Recipes", "#7c3aed", "token-mean + Clip-Higher，熵膨胀至 0.398"),
        ("E7_R_dr", "R_dr (A1+N2, Dr.GRPO)", "Recipes", "#7c3aed", "Dr.GRPO 完整配方"),
        ("E7_A1N1C2", "A1+N1+C2 (CISPO recipe)", "Recipes", "#7c3aed", "A1 + N1 + CISPO，1.7B 亚军 (+2.2 pp)"),
        ("E7_R_cispo", "R_cispo (C2+N1+0.28)", "Recipes", "#7c3aed", "CISPO + N1 + 0.28，1.7B 冠军 (+2.5 pp)"),
    ]
    forest_items = []
    for arm, label, group, color, desc in items_spec:
        sub = [r for r in recs if r["tier"] == "S" and r["arm"] == arm]
        val, lo, hi = ci_map[arm]
        forest_items.append({
            "arm": arm,
            "label": label,
            "group": group,
            "color": color,
            "desc": desc,
            "n_seeds": len(sub),
            "delta": val,
            "ci_lo": lo,
            "ci_hi": hi,
            "sig": bool(lo > 0 or hi < 0),
            "math500_avg16": r2(mean_vals([r["math500_avg16"] for r in sub])),
            "math500_greedy": r2(mean_vals([r["math500_greedy"] for r in sub])),
            "aime24": r2(mean_vals([r["aime24_avg16"] for r in sub])),
            "aime25": r2(mean_vals([r["aime25_avg16"] for r in sub])),
            "aime26": r2(mean_vals([r["aime26_avg16"] for r in sub])),
            "aime_avg": r2(mean_vals([(r["aime24_avg16"] + r["aime25_avg16"] + r["aime26_avg16"]) / 3.0 for r in sub])),
            "amc23": r2(mean_vals([r["amc23_avg16"] for r in sub])),
            "cap_hit": r2(mean_vals([r["cap_hit_rate"] for r in sub])),
            "entropy_end": r3(mean_vals([r["sys"]["entropy_final"] for r in sub])),
        })

    save_json("e7_forest.json", {"baseline_g0": g0_base, "items": forest_items})

    # E7 mechanisms: length bias + entropy curves
    arms_l = [
        ("Base_1p7B", "Base 1.7B"),
        ("E6_G0", "G0 (seq/tok)"),
        ("E7_N1", "N1 (tok-mean)"),
        ("E7_N2", "N2 (÷L_max)"),
        ("E7_A1N1", "A1+N1"),
        ("E7_C3_0.05", "C3 DPPO"),
        ("E7_A1N1C2", "A1+N1+C2"),
        ("E7_R_cispo", "R_cispo"),
    ]
    length_bars = []
    for arm, label in arms_l:
        sub = [r for r in recs if r["tier"] == "S" and r["arm"] == arm]
        cl = mean_vals([r["math500_correct_len"] for r in sub])
        wl = mean_vals([r["math500_wrong_len"] for r in sub])
        cap = mean_vals([r["cap_hit_rate"] for r in sub])
        length_bars.append({
            "arm": arm,
            "label": label,
            "correct_len": int(round(cl)),
            "wrong_len": int(round(wl)),
            "ratio": r2(wl / cl) if cl > 0 else 0,
            "cap_hit": r2(cap),
        })

    ent_cfgs = [
        ("E6_G0", ["S_E6_G0_s0_poolB", "S_E6_G0_s1_poolB", "S_E6_G0_s2_poolB"], "G0 (ε=0.2, end=0.044)", "#64748b", "solid"),
        ("E7_C1", ["S_E7_C1_s0_poolB", "S_E7_C1_s1_poolB", "S_E7_C1_s2_poolB"], "C1 Clip-Higher 0.28 (end=0.363)", "#dc2626", "solid"),
        ("E7_C2", ["S_E7_C2_s0_poolB", "S_E7_C2_s1_poolB", "S_E7_C2_s2_poolB"], "C2 CISPO 0.2 (end=0.088)", "#0d9488", "solid"),
        ("E7_C3_0.05", ["S_E7_C3_0.05_s0_poolB"], "C3 DPPO-TV 0.05 (end=0.119)", "#7c3aed", "dashdot"),
        ("E7_R_cispo", ["S_E7_R_cispo_s0_poolB"], "R_cispo (end=0.092)", "#2563eb", "dashed"),
    ]
    entropy_curves = []
    for arm, rns, label, color, style in ent_cfgs:
        xs, mean, std = agg_curve(curves, rns, "entropy")
        valid = [(x, m, s) for x, m, s in zip(xs, mean, std) if not math.isnan(m)]
        xs = [v[0] for v in valid]
        mean = [v[1] for v in valid]
        std = [v[2] for v in valid]
        sm = smooth(mean, 9)
        sm_lo = smooth([max(0.0, m - s) for m, s in zip(mean, std)], 9)
        sm_hi = smooth([m + s for m, s in zip(mean, std)], 9)
        idx = list(range(0, len(xs), 3))
        if idx[-1] != len(xs) - 1:
            idx.append(len(xs) - 1)
        entropy_curves.append({
            "arm": arm,
            "label": label,
            "color": color,
            "style": style,
            "n_seeds": len(rns),
            "points": [
                {"step": int(xs[i]), "raw": r3(mean[i]), "smooth": r3(sm[i]), "lo": r3(sm_lo[i]), "hi": r3(sm_hi[i])}
                for i in idx
            ],
        })

    save_json("e7_mechanisms.json", {"length_bars": length_bars, "entropy_curves": entropy_curves})


def build_e8(bundle: dict) -> None:
    recs = bundle["run_records"]
    m_arms = [
        ("Base_4B", "Base 4B", "#94a3b8"),
        ("E5_PPO4", "PPO4 (GAE95)", "#ea580c"),
        ("E5_PPO4_MC_W20", "PPO4 (MC+W20)", "#2563eb"),
        ("E6_G0", "GRPO (G0)", "#0d9488"),
        ("E7_A1N1", "GRPO+A1N1", "#7c3aed"),
    ]
    tier_m = []
    for arm, label, color in m_arms:
        r = next(x for x in recs if x["tier"] == "M" and x["arm"] == arm)
        tier_m.append({
            "arm": arm,
            "label": label,
            "color": color,
            "gpuh": r2(r["sys"]["gpu_hours_step_sum"]) if "sys" in r else None,
            "avg_len": int(round(r["avg_len"])),
            "math500_avg16": r2(r["math500_avg16"]),
            "math500_greedy": r2(r["math500_greedy"]),
            "math500_pass8": r2(r["math500_pass8"]),
            "amc23": r2(r["amc23_avg16"]),
            "aime24": r2(r["aime24_avg16"]),
            "aime25": r2(r["aime25_avg16"]),
            "aime26": r2(r["aime26_avg16"]),
            "aime26_clean": r2(r["aime26_clean_avg16"]),
        })

    # Tier-S 38 arms compute-accuracy landscape
    arm_groups: dict[str, list[dict]] = {}
    for r in recs:
        if r["tier"] != "S" or r["arm"] == "Base_1p7B":
            continue
        arm_groups.setdefault(r["arm"], []).append(r)

    tier_s = []
    for arm, sub in sorted(arm_groups.items()):
        ch = arm.split("_")[0]
        tier_s.append({
            "arm": arm,
            "short": arm.replace(f"{ch}_", ""),
            "chapter": ch,
            "n_seeds": len(sub),
            "gpuh": r2(mean_vals([r["sys"]["gpu_hours_step_sum"] for r in sub])),
            "math500_avg16": r2(mean_vals([r["math500_avg16"] for r in sub])),
            "math500_greedy": r2(mean_vals([r["math500_greedy"] for r in sub])),
            "aime_avg": r2(mean_vals([(r["aime24_avg16"] + r["aime25_avg16"] + r["aime26_avg16"]) / 3.0 for r in sub])),
            "amc23": r2(mean_vals([r["amc23_avg16"] for r in sub])),
            "avg_len": int(round(mean_vals([r["avg_len"] for r in sub]))),
            "cap_hit": r2(mean_vals([r["cap_hit_rate"] for r in sub])),
        })

    # Compute Pareto frontier (minimize gpuh, maximize math500_avg16, only for acc > 26.7)
    sorted_s = sorted(tier_s, key=lambda x: (x["gpuh"], -x["math500_avg16"]))
    best_acc = 26.7
    pareto_arms = set()
    for item in sorted_s:
        if item["math500_avg16"] > best_acc:
            pareto_arms.add(item["arm"])
            best_acc = item["math500_avg16"]
    for item in tier_s:
        item["pareto"] = item["arm"] in pareto_arms

    save_json("e8.json", {"base_1p7b_math500": 26.7, "tier_m": tier_m, "tier_s": tier_s})


def main() -> None:
    bundle = json.loads(DATA_JSON.read_text())
    build_e1(bundle)
    build_e2(bundle)
    build_e3(bundle)
    build_e4(bundle)
    build_e5(bundle)
    build_e6(bundle)
    build_e7(bundle)
    build_e8(bundle)
    print("All RL4LLM compact JSON files built successfully!")


if __name__ == "__main__":
    main()
