"""从项目根目录运行 python scripts/plot_retrieval.py，依赖 Matplotlib 和中文字体。"""

import argparse
import json
from pathlib import Path

from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("evaluation/iteration3-comparison.json"))
    args = parser.parse_args()
    rows = json.loads(args.input.read_text(encoding="utf-8"))["splits"]["scene"]["rows"]
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    fig.subplots_adjust(left=.11, right=.85, top=.79, bottom=.25)
    fig.text(.06, .88, f"唐诗检索 Recall@K   ·   {len(rows)} 道新题", fontsize=17,
             weight="bold", color="#163c34")
    ranks = range(1, 6)
    answered = []
    for key, label, color, style, offset in [
        ("hybrid_v2", "第二版", "#845734", "s--", -18),
        ("hybrid", "第三版", "#056957", "o-", 8),
    ]:
        results = [row["strategies"][key] for row in rows]
        hits = [
            sum(bool(set(row["gold_ids"]).intersection(result["retrieved_ids"][:k]))
                for row, result in zip(rows, results))
            for k in ranks
        ]
        ax.plot(ranks, hits, style, color=color, lw=2.2, ms=7)
        for k, count in zip(ranks, hits):
            ax.annotate(str(count), (k, count), xytext=(0, offset), textcoords="offset points",
                        ha="center", color=color, fontsize=11,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        ax.text(5.18, hits[-1], label, va="center", color=color, fontsize=12, weight="bold")
        count = sum(result["response"]["answered_with_gold"] for result in results)
        answered.append(f"{label} {count} 题")

    ax.set(xlim=(.88, 5.1), ylim=(0, len(rows)), xticks=list(ranks), yticks=range(0, len(rows)+1, 6))
    ax.set_ylabel("前 K 名命中题数", fontsize=11)
    ax.set_xlabel("候选诗篇数 K", fontsize=11)
    ax.grid(axis="y", color="#dae4df")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=11, colors="#425650")
    fig.text(.06, .045, "明确作答并引用正确出处     " + "    →    ".join(answered),
             color="#163c34", fontsize=12)
    fig.savefig("reports/iteration3-retrieval.png", dpi=180)


if __name__ == "__main__":
    main()
