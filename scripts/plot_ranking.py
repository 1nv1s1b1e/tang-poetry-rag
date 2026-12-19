"""用第四轮逐题检索结果生成 Recall@K 对照图。依赖 Matplotlib 和中文字体。"""

import json
from pathlib import Path
from statistics import median

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
RANKS = range(1, 6)
METHODS = [
    ("hybrid", "第三版", "#845734", "s--", -11),
    ("rerank", "第四版", "#056957", "o-", 10),
]


def hit_counts(rows, method):
    return [
        sum(bool(set(row["gold_ids"]).intersection(
            row["strategies"][method]["retrieved_ids"][:k]
        )) for row in rows)
        for k in RANKS
    ]


def main():
    source = ROOT / "evaluation/iteration4-ranking.json"
    splits = json.loads(source.read_text(encoding="utf-8"))["splits"]
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    fig.subplots_adjust(left=.09, right=.97, top=.71, bottom=.23, wspace=.25)
    ink = "#163c34"
    fig.text(.04, .90, "唐诗检索  Recall@K", fontsize=19, weight="bold", color=ink)
    fig.text(.04, .82, "纵轴为前 K 首中包含目标诗的题目占比，点旁数字为命中题数。",
             fontsize=12, color="#425650")
    for ax, key, title in zip(axes, ["scene", "holdout"], ["原画面题", "新留出题"]):
        rows = splits[key]["rows"]
        n = len(rows)
        if not n or n != splits[key]["n"]:
            raise ValueError(f"{key} 题数异常")
        ax.set_title(f"{title}   ·   {n} 题", fontsize=14, weight="bold", color=ink, pad=7)
        for method, label, color, style, offset in METHODS:
            counts = hit_counts(rows, method)
            rates = [count / n for count in counts]
            ax.plot(RANKS, rates, style, label=label, color=color, lw=2.4, ms=7)
            for k, rate, count in zip(RANKS, rates, counts):
                ax.annotate(str(count), (k, rate), xytext=(0, offset),
                            textcoords="offset points", ha="center",
                            va="bottom" if offset > 0 else "top",
                            color=color, weight="bold", fontsize=12,
                            bbox=dict(facecolor="white", edgecolor="none", pad=.4))
        ax.set(xlim=(.8, 5.2), ylim=(.46, 1.04), xticks=list(RANKS),
               yticks=[.5, .6, .7, .8, .9, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("候选诗篇数 K", fontsize=12, color=ink)
        ax.grid(axis="y", color="#dae4df")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=11, colors="#425650")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.97, .97), ncol=2, fontsize=13, frameon=False,
               labelcolor="linecolor", borderaxespad=0)
    holdout = splits["holdout"]["rows"]
    times = [
        f"{label} {median(r['strategies'][key]['retrieval_ms'] for r in holdout):.2f} ms"
        for key, label, *_ in METHODS
    ]
    fig.text(.04, .052, f"{len(holdout)} 道新题的单题检索中位耗时     " + "    →    ".join(times),
             fontsize=13, color=ink)
    fig.savefig(ROOT / "reports/iteration4-ranking.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
