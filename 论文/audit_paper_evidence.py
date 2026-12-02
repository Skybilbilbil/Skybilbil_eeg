# -*- coding: utf-8 -*-
"""复算 v20 的融合逐人表、配对统计和实现差异，生成论文配图。"""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.stats import binomtest, pearsonr, spearmanr
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'MAtt_baseline'
RESULTS = BASE / 'results'
OUT = RESULTS / 'paper_v20_audit'
sys.path.insert(0, str(BASE))
from mAtt.utils import orthogonal_projection

LOW = [1, 3, 4, 5]
HIGH = [0, 2, 6, 7, 8]
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans'],
                     'axes.unicode_minus': False, 'font.size': 10, 'savefig.dpi': 180})


def read(relative):
    return json.loads((RESULTS / relative).read_text(encoding='utf-8'))


def scores(probability, labels, subjects):
    correct = probability.argmax(1) == labels
    per = [float(correct[subjects == i].mean()) for i in range(9)]
    return {'pooled': float(correct.mean()), 'low4': float(np.mean(np.array(per)[LOW])),
            'high5': float(np.mean(np.array(per)[HIGH])),
            'per_subject': {f'S{i+1:02d}': value for i, value in enumerate(per)}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [RESULTS / family / f'pred_{seed}.npz'
               for family in ['mixopt_d12', 'mixopt_d18pred'] for seed in [42, 2024, 7]]
    arrays = [np.load(path) for path in sources]
    labels, subjects = arrays[0]['yte'], arrays[0]['sb']
    assert all(np.array_equal(a['yte'], labels) and np.array_equal(a['sb'], subjects) for a in arrays)
    deep = np.mean([a['p_deep'] for a in arrays], axis=0)
    classic = arrays[0]['p_cls']
    fused = 0.7 * deep + 0.3 * classic
    result = {'sources_sha256': {str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sources},
              'n_test': len(labels), 'weight': 0.7,
              'classic': scores(classic, labels, subjects),
              'deep_family': scores(deep, labels, subjects),
              'fusion': scores(fused, labels, subjects)}
    a, b = classic.argmax(1) == labels, fused.argmax(1) == labels
    wins, losses = int((b & ~a).sum()), int((a & ~b).sum())
    difference = np.array([b[subjects == i].mean() - a[subjects == i].mean() for i in range(9)])
    rng = np.random.default_rng(42)
    interval = np.quantile(difference[rng.integers(0, 9, (20000, 9))].mean(1), [0.025, 0.975])
    result['paired'] = {'wins': wins, 'losses': losses,
                        'mcnemar_exact_p': float(binomtest(wins, wins + losses).pvalue),
                        'subject_bootstrap_95': interval.tolist(),
                        'scope': 'conditional exploratory comparison on repeatedly inspected E'}
    val_a = arrays[0]
    val_b = arrays[3]
    assert np.array_equal(val_a['yva'], val_b['yva'])
    val_deep = (val_a['p_d_va'] + val_b['p_d_va']) / 2
    curve = {str(round(float(w), 2)): float(((w * val_deep + (1 - w) * val_a['p_c_va']).argmax(1)
                                            == val_a['yva']).mean())
             for w in np.arange(0, 1.001, 0.05)}
    result['validation'] = {'n': len(val_a['yva']), 'models': 2,
                            'test_models': 6, 'weight_curve': curve,
                            'selected': float(max(curve, key=curve.get)),
                            'split': 'default_rng(42).permutation, unstratified'}
    torch.manual_seed(42)
    weight = torch.linalg.qr(torch.randn(20, 12, dtype=torch.float64))[0]
    gradient = torch.randn_like(weight)
    projected = orthogonal_projection(gradient, weight)
    at_zero = orthogonal_projection(gradient, torch.zeros_like(weight))
    result['projection'] = {
        'current_tangent_residual': float(torch.linalg.norm(weight.T @ projected + projected.T @ weight)),
        'zero_point_tangent_residual': float(torch.linalg.norm(weight.T @ at_zero + at_zero.T @ weight)),
        'zero_point_equals_gradient': bool(torch.equal(at_zero, gradient)),
    }
    erd = read('erd_class_diff/erd_class_diff.json')['per_subject']
    values = list(erd.values())
    p0 = [v['acc_mu_topog_by_session']['s0'] for v in values]
    p1 = [v['acc_mu_topog_by_session']['s1'] for v in values]
    result['mu_power_accuracy_retest'] = {'pearson': float(pearsonr(p0, p1).statistic),
                                          'spearman': float(spearmanr(p0, p1).statistic)}

    fig, ax = plt.subplots(figsize=(10, 3.3))
    ax.set_axis_off()
    boxes = [
        ('节律与特征依据', 'μ/β 功率与空间协变\n协方差 → SPD 几何'),
        ('个体差异测量', '身份、噪声地板、ERD\n类差分与跨日变化'),
        ('按假设逐项验证', '频带、时间窗、对齐\n逐层探针与读出对照'),
        ('共享跨日算法', '深度族 + 经典读出\n验证选择与逐人评估'),
    ]
    for i, (title, body) in enumerate(boxes):
        x = .015 + i * .25
        patch = FancyBboxPatch((x, .19), .215, .62, boxstyle='round,pad=0.012',
                               transform=ax.transAxes, facecolor='#f0f5fa', edgecolor='#416789')
        ax.add_patch(patch)
        ax.text(x + .1075, .67, title, ha='center', va='center', transform=ax.transAxes, weight='bold')
        ax.text(x + .1075, .42, body, ha='center', va='center', transform=ax.transAxes, linespacing=1.8)
        if i < 3:
            ax.annotate('', xy=(x + .247, .50), xytext=(x + .218, .50), xycoords='axes fraction',
                        arrowprops={'arrowstyle': '->', 'color': '#416789', 'lw': 1.5})
    fig.savefig(OUT / 'research_path.png', bbox_inches='tight')
    plt.close(fig)

    baseline = read('official_crosssession/official_crosssession.json')['per_subject_seed42']
    fig, ax = plt.subplots(figsize=(9, 3.8))
    names = list(baseline)
    x = np.arange(9)
    colors = ['#bf4e45' if i in LOW else '#386f9c' for i in range(9)]
    ax.bar(x, [baseline[s] * 100 for s in names], color=colors, width=.6)
    ax.axhline(58.53, color='#6c6c6c', linestyle='--', lw=1, label='混合 58.53%')
    ax.set(xticks=x, xticklabels=names, ylabel='测试精度 (%)', ylim=(0, 87))
    for i, name in enumerate(names):
        ax.text(i, baseline[name] * 100 + 1, f'{baseline[name]*100:.1f}', ha='center', fontsize=9)
    ax.legend(frameon=False)
    ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / 'official_baseline_subjects.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={'width_ratios': [2, 1]})
    for offset, key, label, color in [(-.24, 'classic', '经典', '#7b838d'),
                                     (0, 'deep_family', '深度六支族', '#9cafbf'),
                                     (.24, 'fusion', '融合', '#245a81')]:
        axes[0].bar(x + offset, [result[key]['per_subject'][s] * 100 for s in names],
                     width=.24, label=label, color=color)
    axes[0].set(xticks=x, xticklabels=names, ylabel='测试精度 (%)', ylim=(0, 100))
    axes[0].legend(frameon=False, ncol=3, fontsize=9)
    axes[0].grid(axis='y', alpha=.2)
    axes[1].bar(names, difference * 100, color=colors)
    axes[1].axhline(0, color='black', lw=.8)
    axes[1].set(ylabel='融合相对经典增量 (百分点)')
    axes[1].tick_params(axis='x', rotation=60)
    axes[1].grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / 'fusion_subjects.png')
    plt.close(fig)

    trace = read('pipeline_attribution/pipeline_attribution.json')['runs']
    levels = ['01_入口_22通道协方差', 'conv1_协方差', 'conv2_协方差', '后端切空间出口']
    layer_rows = []
    fig, ax = plt.subplots(figsize=(8.5, 3.7))
    for key, label, color, style in [
        ('low4_full', '逐人探针·低四', '#bf4e45', '-'),
        ('shared_low4', '共享读出·低四', '#bf4e45', '--'),
        ('high5_full', '逐人探针·高五', '#386f9c', '-'),
        ('shared_high5', '共享读出·高五', '#386f9c', '--'),
    ]:
        values = [np.mean([run['trace'][level][key] for run in trace.values()]) * 100 for level in levels]
        ax.plot(range(4), values, marker='o', color=color, linestyle=style, label=label)
    for level in levels:
        fields = ['low4_full', 'high5_full', 'shared_low4', 'shared_high5', 'shared_test']
        layer_rows.append({'level': level, 'dim': trace['seed42']['trace'][level]['dim'],
                           **{key: float(np.mean([run['trace'][level][key] for run in trace.values()]))
                              for key in fields}})
    result['historical_layers'] = layer_rows
    ax.set(xticks=range(4), xticklabels=['入口协方差', '空间卷积后', '时序卷积后', '后端切空间'],
           ylabel='线性读出精度 (%)', ylim=(25, 85))
    ax.grid(axis='y', alpha=.2)
    ax.legend(frameon=False, ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'layer_readability.png')
    plt.close(fig)
    (OUT / 'paper_v20_audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'sources_sha256'}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
