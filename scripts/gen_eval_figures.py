# -*- coding: utf-8 -*-
"""生成论文图 4.4 / 6.1 / 6.2（灰度单色风格，与原图一致）。

数据口径：六路自适应混合推荐引擎，MySQL 8.0.43 实测，3 次均值。
用法：python scripts/gen_eval_figures.py
输出：docs/论文图/fig_4_4_weights.png、fig_6_1_active.png、fig_6_2_cold.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "docs", "论文图")


def pick_cjk_font():
    for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Serif CJK SC", "SimHei", "Microsoft YaHei"):
        try:
            font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
            return name
        except Exception:
            continue
    return "DejaVu Sans"


CJK = pick_cjk_font()
plt.rcParams["font.sans-serif"] = [CJK, "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False


def grouped_bars(groups, series, out, ylabel, ylim, ystep, figsize, dpi,
                 colors, hatches=None, value_labels=True, bar_label_fs=7.5,
                 tick_fs=13, ylabel_fs=15, legend_fs=10, ncol=3,
                 x_labels=None, xlabel=None, bottom=0.16, left=0.105):
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    n = len(series)
    width = 0.84 / n
    x = range(len(groups))
    for i, (name, vals) in enumerate(series):
        offs = [xi - 0.42 + width * (i + 0.5) for xi in x]
        hatch = hatches[i] if hatches else None
        bars = ax.bar(offs, vals, width=width * 0.92, label=name,
                      color=colors[i], edgecolor="black", linewidth=0.6, hatch=hatch)
        if value_labels:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + ylim * 0.012, f"{v:.3f}",
                        rotation=90, ha="center", va="bottom", fontsize=bar_label_fs)
    ax.set_ylim(0, ylim)
    ax.set_yticks([round(ystep * k, 2) for k in range(int(ylim / ystep) + 1)])
    ax.set_ylabel(ylabel, fontsize=ylabel_fs)
    ax.set_xticks(list(x))
    ax.set_xticklabels(x_labels or groups, fontsize=tick_fs, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=ylabel_fs, labelpad=10)
    ax.tick_params(axis="y", labelsize=tick_fs, direction="in")
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)
    ax.grid(axis="y", linestyle=":", color="0.55", linewidth=0.9)
    ax.set_axisbelow(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=ncol, frameon=False,
              fontsize=legend_fs, handlelength=1.4, columnspacing=1.6, handletextpad=0.5)
    fig.subplots_adjust(left=left, right=0.975, bottom=bottom, top=0.84)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    print("saved", out)


# ---------------- 图 4.4 六档五路权重分布 ----------------
tiers = ["0\n(0)", "1\n(1–3)", "2\n(4–10)", "3\n(11–30)", "4\n(31–100)", "5\n(101+)"]
w_cf = [0.00, 0.03, 0.40, 0.52, 0.58, 0.60]
w_cb = [0.50, 0.70, 0.27, 0.19, 0.15, 0.10]
w_pop = [0.45, 0.25, 0.18, 0.17, 0.15, 0.16]
w_exp = [0.05, 0.02, 0.05, 0.04, 0.03, 0.02]
w_vec = [0.00, 0.00, 0.10, 0.08, 0.09, 0.12]

grouped_bars(
    tiers,
    [("CF", w_cf), ("内容", w_cb), ("热度", w_pop), ("探索", w_exp), ("向量", w_vec)],
    os.path.join(OUT, "fig_4_4_weights.png"),
    ylabel="权重", ylim=0.75, ystep=0.1,
    figsize=(20.24, 9.68), dpi=100,
    colors=["#1a1a1a", "white", "#a6a6a6", "white", "#737373"],
    hatches=[None, "///", None, "...", "\\\\\\"],
    value_labels=False, tick_fs=34, ylabel_fs=36, legend_fs=26, ncol=5,
    xlabel="档位（交互次数区间）", bottom=0.24, left=0.155,
)

# ---------------- 图 6.1 / 6.2 五算法 × 六指标 ----------------
ALGOS = ["CF", "纯 ItemCF", "ALS", "Content-Based", "Hybrid"]
ALGO_LABELS = ["CF\n(UserCF+ItemCF)", "纯 ItemCF", "ALS", "Content-Based", "Hybrid"]
METRICS = ["P@5", "P@10", "R@5", "R@10", "NDCG@5", "NDCG@10"]
g = ["#1a1a1a", "#4a4a4a", "#767676", "#9d9d9d", "#c2c2c2", "#e3e3e3"]

active = {
    "CF": [0.377, 0.240, 0.410, 0.510, 0.435, 0.487],
    "纯 ItemCF": [0.367, 0.242, 0.403, 0.523, 0.429, 0.491],
    "ALS": [0.056, 0.049, 0.064, 0.106, 0.063, 0.085],
    "Content-Based": [0.349, 0.209, 0.377, 0.447, 0.418, 0.452],
    "Hybrid": [0.386, 0.252, 0.426, 0.541, 0.470, 0.530],
}
cold = {
    "CF": [0.070, 0.049, 0.070, 0.098, 0.075, 0.090],
    "纯 ItemCF": [0.065, 0.049, 0.065, 0.098, 0.071, 0.088],
    "ALS": [0.042, 0.030, 0.042, 0.060, 0.042, 0.052],
    "Content-Based": [0.153, 0.142, 0.153, 0.284, 0.164, 0.233],
    "Hybrid": [0.150, 0.143, 0.150, 0.285, 0.155, 0.229],
}

for data, fname, ylim in (
    (active, "fig_6_1_active.png", 0.60),
    (cold, "fig_6_2_cold.png", 0.32),
):
    grouped_bars(
        ALGOS,
        [(m, [data[a][i] for a in ALGOS]) for i, m in enumerate(METRICS)],
        os.path.join(OUT, fname),
        ylabel="指标值", ylim=ylim, ystep=0.1,
        figsize=(12.12, 6.49), dpi=100,
        colors=g, value_labels=True, bar_label_fs=13, tick_fs=22, ylabel_fs=24,
        legend_fs=17, ncol=6, x_labels=ALGO_LABELS,
    )
