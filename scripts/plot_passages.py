"""Draw retrieval and paragraph support comparisons from the recorded answers."""
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
INK = '#183f39'
BASE = '#986044'
OUR = '#136952'
MUTED = '#456159'


def main():
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei']
    data = json.loads((ROOT / 'evaluation/iteration7-blind.json').read_text(encoding='utf8'))
    metrics = data['summary']
    rows = data['rows']
    total = len(rows)
    reference = sum(len(item['expected_support']) for item in rows)
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 5.3), gridspec_kw={'width_ratios': [1, 1.15]})
    figure.subplots_adjust(left=.08, right=.93, top=.71, bottom=.23, wspace=.53)
    figure.text(.04, .905, '找到一首诗以后，能指出哪些诗句支持答案？', fontsize=18,
                weight='bold', color=INK)
    figure.text(.04, .823, f'{total} 道独立画面题  /  共标注 {reference} 联  /  两种方法使用相同的原诗与生成模型',
                color=MUTED, fontsize=11.5)
    left, right = axes
    ranks = list(range(1, 6))
    for method, label, color, style, offset in [('rerank', '第六版 · 原诗重排', BASE, 's--', -.16),
                                                ('passage', '第七版 · 分联检索与重排', OUR, 'o-', .16)]:
        counts = metrics[method]['hits_at_k']
        left.plot(ranks, [amount / total for amount in counts], style, color=color, lw=2.2, ms=7, label=label)
        for rank, amount in zip(ranks, counts):
            left.annotate(f'{amount}/{total}', (rank, amount / total), xytext=(0, 10 if offset > 0 else -18),
                          textcoords='offset points', ha='center', fontsize=10.5, color=color, weight='bold')
        values = [metrics[method]['correct'], metrics[method]['full_support'],
                  sum(len(set(item[method]['response']['support']) & set(item['expected_support'])) for item in rows)]
        for pos, count, maximum in zip([2, 1, 0], values, [total, total, reference]):
            percentage = count / maximum
            right.barh(pos + offset, percentage, height=.235, color=color)
            right.text(percentage + .024, pos+offset, f'{count}/{maximum}', ha='left', va='center',
                       fontsize=11, color=color, weight='bold')
    left.set(xlim=(.68, 5.32), ylim=(.887, 1.035), xticks=ranks, yticks=[.90, .925, .95, .975, 1])
    left.set_title('前 K 首中含正确作品的比例', fontsize=13, color=INK, weight='bold')
    left.set_xlabel('候选作品数 K', fontsize=11, color=MUTED)
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    right.set(xlim=(0, 1.22), ylim=(-.54, 2.51), xticks=[0, .25, .5, .75, 1], yticks=[0, 1, 2])
    right.set_title('回答与标出的原文', fontsize=13, color=INK, weight='bold')
    right.set_yticklabels(['标对的诗联', '标全的题', '直接答对的题'])
    right.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for axis, direction in [(left, 'y'), (right, 'x')]:
        axis.grid(axis=direction, color='#dfe8e2', lw=.8)
        axis.set_axisbelow(True)
        axis.tick_params(axis='both', labelsize=10, length=0, pad=6, colors=MUTED)
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.legend(*left.get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False,
                  fontsize=11.5, bbox_to_anchor=(.5, .014), columnspacing=3)
    figure.savefig(ROOT / 'reports/iteration7-evidence.png', dpi=146, facecolor='white')
    plt.close(figure)


if __name__ == '__main__':
    main()
