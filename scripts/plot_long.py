"""Plot paired long-context trials without counting three placements as new questions."""
import json
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, PINE, GOLD, BLUE = '#183f39', '#47635a', '#106554', '#95592b', '#395e8b'


def main():
    rows = json.loads((ROOT / 'evaluation/final-long-acceptance.json').read_text(encoding='utf8'))['rows']
    if len(rows) != 8:
        raise ValueError('Unexpected paired suite')
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei']
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.4, 5.45))
    figure.subplots_adjust(left=.070, right=.956, top=.704, bottom=.234, wspace=.34)
    figure.text(.035, .895, '把指定作品放在长文的不同位置，选段结果会变吗？',
                fontsize=18, weight='bold', color=INK)
    figure.text(.035, .812, '每个位置均为相同的 8 题。两首诗的段号同时符合预先标注的证据才计为一次命中。',
                fontsize=11.5, color=MUTED)
    positions = ['early', 'middle', 'late']
    for key, label, color, offset in [('unmarked', '普通排版', GOLD, -.165),
                                       ('marked', '标出作品边界', PINE, .165)]:
        counts = [sum(cell['initial_hits'] == 2 for row in rows for cell in row[key]
                      if cell['where'] == position) for position in positions]
        bars = left.bar(np.arange(3) + offset, counts, width=.29, label=label, color=color)
        left.bar_label(bars, labels=[str(n) + '/8' for n in counts], padding=4, color=color, fontsize=11, weight='bold')
    left.set(xticks=list(range(3)), yticks=[0, 2, 4, 6, 8], ylim=(0, 9.6))
    left.set_xticklabels(['开头', '中间', '末尾'])
    left.set_title('长文初选 · 各位置命中的题数', loc='left', fontsize=13, weight='bold', color=INK)
    left.legend(frameon=False, ncol=2, fontsize=10.5, loc='lower center', bbox_to_anchor=(.5, -.38))
    for column, key in enumerate(['unmarked', 'marked']):
        for index, (field, color, label) in enumerate([('initial_hits', GOLD, '长文初选'),
                                                       ('review_hits', PINE, '指定作品复核')]):
            count = sum(cell[field] == 2 for row in rows for cell in row[key])
            bars = right.bar([column + (index-.5)*.3], [count], width=.25, label=label if not column else None, color=color)
            right.bar_label(bars, labels=[f'{count}/24'], padding=4, color=color, fontsize=11, weight='bold')
    right.set(xticks=[0, 1], yticks=[0, 6, 12, 18, 24], ylim=(0, 28.8), xlim=(-.45, 1.45))
    right.set_xticklabels(['普通排版', '标出作品边界'])
    right.set_title('同题重复 3 个位置 · 共 24 次', loc='left', fontsize=13, weight='bold', color=INK)
    right.legend(frameon=False, ncol=2, fontsize=10.5, loc='lower center', bbox_to_anchor=(.5, -.38))
    for axis in [left, right]:
        axis.grid(axis='y', color='#dfe8e2', lw=.8)
        axis.set_axisbelow(True)
        axis.tick_params(axis='both', labelsize=10.5, length=0, pad=6, colors=MUTED)
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.savefig(ROOT / 'reports/final-long-context.png', dpi=154, facecolor='white')
    plt.close(figure)


if __name__ == '__main__':
    main()
