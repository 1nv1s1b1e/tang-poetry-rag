"""Plot consecutive correct conversations using the archived per-turn observations."""
from collections import defaultdict
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
INK = '#183f39'
METHODS = [('v5', '第五版', '#935328', 's--'), ('v6', '第六版', '#166b5a', 'o-')]


def prefixes(dataset, version):
    path = ROOT / 'evaluation' / f'iteration6-{dataset}-{version}.json'
    data = json.loads(path.read_text(encoding='utf8'))
    sessions = defaultdict(list)
    for row in data['details']:
        sessions[(row['group'], row['lane'])].append(row['pass'])
    if len(sessions) != data['sessions']['total']:
        raise ValueError('Incomplete sessions')
    result = []
    for turn in range(1, 6):
        active = [outcomes for outcomes in sessions.values() if len(outcomes) >= turn]
        if not active:
            break
        result.append((sum(all(outcomes[:turn]) for outcomes in active), len(active)))
    return result


def main():
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei']
    figure, axes = plt.subplots(1, 2, figsize=(10.7, 5.2))
    figure.subplots_adjust(left=.085, right=.97, top=.72, bottom=.22, wspace=.23)
    figure.text(.035, .905, '接着问到第几轮，回答还一直正确？', fontsize=19, weight='bold', color=INK)
    figure.text(.035, .827, '各点标出从第一轮到本轮全部答对的会话数，以及实际问到这一轮的会话总数。',
                color='#50685e', fontsize=11.5)
    for axis, dataset, heading in zip(axes, ['cases', 'audit'], ['开发题 · 12 段会话', '独立新题 · 8 段会话']):
        for version, label, color, style in METHODS:
            counts = prefixes(dataset, version)
            rounds = list(range(1, len(counts) + 1))
            rates = [success / total for success, total in counts]
            axis.plot(rounds, rates, style, color=color, lw=2.3, ms=6, label=label)
            for turn, rate, (success, total) in zip(rounds, rates, counts):
                offset = 9 if version == 'v6' else -11 if rate >= .7 else 9
                if dataset == 'cases' and turn == 1 and version == 'v5':
                    continue
                axis.annotate(f'{success}/{total}', (turn, rate), xytext=(0, offset),
                              textcoords='offset points', ha='center', va='bottom' if offset > 0 else 'top',
                              color=color, fontsize=11, weight='bold',
                              bbox=dict(facecolor='white', edgecolor='none', pad=.2))
        axis.set_title(heading, fontsize=13, color=INK, weight='bold', pad=8)
        axis.set(xticks=rounds, xlim=(.7, 5.3), yticks=[0, .25, .5, .75, 1], ylim=(-.06, 1.19))
        axis.set_xticklabels([f'第{step}轮' for step in rounds])
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis='y', color='#dde5e1', linewidth=.8)
        axis.set_axisbelow(True)
        axis.tick_params(axis='both', labelsize=10, length=0, pad=7, colors='#4c6159')
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False,
                  fontsize=12, bbox_to_anchor=(.5, .02), columnspacing=3)
    figure.savefig(ROOT / 'reports/iteration6-dialogue.png', dpi=150, facecolor='white')
    plt.close(figure)


if __name__ == '__main__':
    main()
