"""Generate the LoRA training curves and the quotation-verification plot."""
import json
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
INK = '#183f39'
MUTED = '#47635a'
PINE = '#066555'
GOLD = '#90632b'
BLUE = '#557694'


def read(suffix):
    return json.loads((ROOT / 'evaluation' / f'iteration8-{suffix}.json').read_text(encoding='utf8'))


def axis_style(axis, title, direction='y'):
    axis.set_title(title, fontsize=12.5, weight='bold', color=INK, loc='left', pad=12)
    axis.grid(axis=direction, color='#dfe8e2', lw=.8)
    axis.set_axisbelow(True)
    axis.tick_params(axis='both', labelsize=10.5, length=0, pad=7, colors=MUTED)
    for spine in axis.spines.values():
        spine.set_visible(False)


def setup(title, note):
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 5.5))
    figure.subplots_adjust(left=.088, right=.94, top=.715, bottom=.223, wspace=.34)
    figure.text(.042, .906, title, fontsize=18, weight='bold', color=INK)
    figure.text(.042, .826, note, fontsize=11.4, color=MUTED)
    return figure, axes


def training():
    figure, (left, right) = setup('LoRA 学会了选出处，换个问法还行吗？',
                                  '同一份 768 题训练集，三次随机初始化。右图统计另选的 36 道自然问法。')
    for key, colour, style in [('a', PINE, '-'), ('b', GOLD, '--'), ('c', BLUE, ':')]:
        logs = read('lora-' + key)['epochs']
        losses = np.array([loss for entry in logs for loss in entry['batch_loss']])
        means = losses.reshape(-1, 16).mean(axis=1)
        steps = np.arange(1, len(means) + 1) * 4
        left.plot(steps, np.maximum(means, 1e-5), style, lw=2.2, label='LoRA ' + key.upper(), color=colour)
    left.set_yscale('log')
    left.set(xticks=[4, 24, 48, 72, 96, 120, 144], yticks=[1, .1, .01, .001, .0001, .00001])
    left.set_yticklabels(['1', '0.1', '0.01', '0.001', '0.0001', '0.00001'])
    left.tick_params(which='minor', length=0)
    left.set_xlabel('优化步数（每 4 步取平均）', color=MUTED, fontsize=10.5)
    axis_style(left, '训练损失 · 对数刻度')
    data = read('selector-checks')['scores']
    for model, colour, style in [('base', '#67736c', 'x-'), ('lora-a', PINE, 'o-'),
                                 ('lora-b', GOLD, 's--'), ('lora-c', BLUE, '^:')]:
        values = [data[model][name]['summary']['correct'] for name in
                  ['natural', 'natural_rotation_1', 'natural_rotation_2', 'natural_rotation_3']]
        right.plot(range(4), values, style, label='原模型' if model == 'base' else 'LoRA ' + model[-1].upper(),
                   color=colour, lw=2.2, ms=7)
    right.set(xticks=list(range(4)), yticks=[0, 6, 12, 18, 24, 30, 36], ylim=(-1, 38))
    right.set_xticklabels(['原顺序', '左移 1 位', '左移 2 位', '左移 3 位'])
    right.set_xlabel('四首候选诗的顺序', color=MUTED, fontsize=10.5)
    axis_style(right, '答对题数 · 每轮总计 36 题')
    figure.legend(*right.get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False,
                  fontsize=11, bbox_to_anchor=(.5, .007), columnspacing=2.5)
    figure.savefig(ROOT / 'reports/iteration8-lora.png', dpi=148, facecolor='white')
    plt.close(figure)


def attribution():
    figure, (left, right) = setup('作者或诗名记错时，系统能指出来吗？',
                                  '36 道独立核验题。每类 12 题，其中 6 题的前提正确，另 6 题故意给出错误线索。')
    figure.subplots_adjust(left=.141, right=.96, bottom=.216, wspace=.56)
    for version, colour, label, offset in [('v7', GOLD, '第七版', .175), ('v8', PINE, '第八版', -.175)]:
        data = read('final-' + version)['summary']
        values = [data['by_kind'][kind] for kind in ['pair', 'author', 'title']]
        for axis, amounts, denominators in [
                (left, values, [12, 12, 12]),
                (right, [data['positive_cited'], data['explicit_refusals'], data['corrected']], [18, 18, 18])]:
            for position, amount, total in zip(range(2, -1, -1), amounts, denominators):
                axis.barh(position + offset, amount, height=.275, color=colour, label=label if position == 2 else None)
                axis.text(amount + .25, position + offset, f'{amount}/{total}', va='center', ha='left',
                          color=colour, fontsize=10.8, weight='bold')
    for axis, maximum, heading, labels in [
            (left, 12, '各类问题答对多少', ['两句是否同诗', '核对作者', '核对题名']),
            (right, 18, '给出的出处能否核实', ['答对正例', '指出错误前提', '另列真实出处'])]:
        axis.set(xlim=(0, maximum * 1.23), ylim=(-.56, 2.56), xticks=list(range(0, maximum + 1, 3)),
                 yticks=[2, 1, 0])
        axis.set_yticklabels(labels)
        axis.set_xlabel('题数', color=MUTED, fontsize=11)
        axis_style(axis, heading, 'x')
    figure.legend(*left.get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False,
                  fontsize=11, bbox_to_anchor=(.5, .005), columnspacing=3)
    figure.savefig(ROOT / 'reports/iteration8-attribution.png', dpi=148, facecolor='white')
    plt.close(figure)


if __name__ == '__main__':
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei']
    training()
    attribution()
