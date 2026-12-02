"""被试内三seed集成 与 共享融合(+个人M谱校正) 的跨线概率融合，零训练，只读已保存的E概率。

两条线的输入特征不同：被试内 = 官方438点、无额外EA；共享 = 562点+逐人EA。
二者在T内没有公共的未训练试次(共享模型已训练过被试内的验证折)，权重无法合法地在T内选，
所以主比较的权重事先固定为 w_within=0.5，不用E调参；权重扫描仅作描述性展示。

主比较：  0.5*被试内三seed集成 + 0.5*共享融合(+个人谱)   对   被试内三seed集成
材料归因：共享一侧分别用 未校正 / 本人谱 / 他人平均谱 / 循环他人谱 / 全1谱，其余完全相同。
"""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'MAtt_baseline/results'
WITHIN = RES / 'individual_csp_init'
SHARED = RES / 'shared_fusion_spectrum/fused_predictions.npz'
OUT = RES / 'within_shared_fusion'
SUBJECTS = tuple(range(1, 10))
SEEDS = (42, 2024, 7)
LOW = np.array([s in (2, 4, 5, 6) for s in SUBJECTS])
W_WITHIN = .5
ARMS = ('baseline', 'personal', 'pooled', 'donor', 'flat')


def within_ensemble():
    probability, labels = [], []
    for s in SUBJECTS:
        runs = [np.load(WITHIN / f'S{s:02d}_original_s{seed}_test.npz') for seed in SEEDS]
        for r in runs[1:]:
            np.testing.assert_array_equal(r['labels'], runs[0]['labels'])
        probability.append(np.mean([r['probability'].astype(np.float64) for r in runs], axis=0))
        labels.append(runs[0]['labels'])
    return np.stack(probability), np.stack(labels)


def accuracy(probability, labels):
    return (probability.argmax(-1) == labels).mean(1)


def report(acc):
    return {'accuracy': float(acc.mean()), 'low4': float(acc[LOW].mean()), 'high5': float(acc[~LOW].mean()),
            'per_subject': {f'S{s:02d}': float(a) for s, a in zip(SUBJECTS, acc)}}


def compare(probability, reference, labels):
    correct, ref = probability.argmax(-1) == labels, reference.argmax(-1) == labels
    diff = correct.mean(1) - ref.mean(1)
    signs = np.array(list(itertools.product((-1., 1.), repeat=9)))
    p = float((np.abs((signs * diff).mean(1)) >= abs(diff.mean()) - 1e-12).mean())
    wins, losses = int((correct & ~ref).sum()), int((ref & ~correct).sum())
    rng = np.random.default_rng(0)
    delta = correct.astype(float) - ref.astype(float)
    boot = np.array([np.mean([rng.choice(delta[i], 288).mean() for i in range(9)]) for _ in range(2000)])
    return {'delta_pp': 100 * float(diff.mean()), 'subject_delta_pp': (100 * diff).tolist(),
            'low4_delta_pp': 100 * float(diff[LOW].mean()), 'high5_delta_pp': 100 * float(diff[~LOW].mean()),
            'subjects_up_down_tie': [int((diff > 1e-12).sum()), int((diff < -1e-12).sum()), int((np.abs(diff) <= 1e-12).sum())],
            'subject_signflip_p': p, 'wins': wins, 'losses': losses,
            'exploratory_mcnemar_p': float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.,
            'paired_bootstrap95_pp': [100 * float(np.percentile(boot, 2.5)), 100 * float(np.percentile(boot, 97.5))]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    within, labels = within_ensemble()
    shared = np.load(SHARED)
    np.testing.assert_array_equal(shared['labels'].reshape(9, 288), labels)
    np.testing.assert_allclose(accuracy(within, labels).mean(), .758873, atol=1e-6)
    shared_p = {a: shared[a].reshape(9, 288, 4) for a in ARMS}
    np.testing.assert_allclose(accuracy(shared_p['baseline'], labels).mean(), .649306, atol=1e-6)

    fused = {a: W_WITHIN * within + (1 - W_WITHIN) * shared_p[a] for a in ARMS}
    result = {'protocol': __doc__, 'w_within_primary': W_WITHIN, 'extra_neural_training': 0,
              'components': {'within_ensemble3': report(accuracy(within, labels)),
                             **{f'shared_{a}': report(accuracy(shared_p[a], labels)) for a in ARMS}},
              'fusion_w0.5': {a: report(accuracy(fused[a], labels)) for a in ARMS},
              'primary_personal_fusion_vs_within_ensemble': compare(fused['personal'], within, labels),
              'baseline_fusion_vs_within_ensemble': compare(fused['baseline'], within, labels),
              'personal_vs_baseline_inside_fusion': compare(fused['personal'], fused['baseline'], labels),
              'personal_vs_pooled_inside_fusion': compare(fused['personal'], fused['pooled'], labels),
              'personal_vs_donor_inside_fusion': compare(fused['personal'], fused['donor'], labels),
              'descriptive_weight_sweep_not_for_selection': {
                  f'{w:.2f}': {a: float(accuracy(w * within + (1 - w) * shared_p[a], labels).mean())
                               for a in ('baseline', 'personal')} for w in (0., .3, .5, .7, .8, .9, 1.)},
              'scope': '零训练；权重事先固定0.5；T→E为数据集官方用法。'}
    (OUT / 'within_shared_fusion.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')

    print('--- components')
    for name, row in result['components'].items():
        print(f"{name:20s} {100 * row['accuracy']:.4f}  low4 {100 * row['low4']:.2f}  high5 {100 * row['high5']:.2f}")
    print('--- fusion w_within=0.5')
    for a, row in result['fusion_w0.5'].items():
        print(f"{a:20s} {100 * row['accuracy']:.4f}  low4 {100 * row['low4']:.2f}  high5 {100 * row['high5']:.2f}")
    for key in ('primary_personal_fusion_vs_within_ensemble', 'baseline_fusion_vs_within_ensemble',
                'personal_vs_baseline_inside_fusion', 'personal_vs_pooled_inside_fusion', 'personal_vs_donor_inside_fusion'):
        r = result[key]
        print(f"{key}: {r['delta_pp']:+.4f}pp up/down/tie {r['subjects_up_down_tie']} signflip p {r['subject_signflip_p']:.4f} "
              f"McNemar {r['wins']}/{r['losses']} p {r['exploratory_mcnemar_p']:.4f} boot95 {[round(x, 2) for x in r['paired_bootstrap95_pp']]}")
        print('   per subject', [round(x, 2) for x in r['subject_delta_pp']])
    print('--- descriptive weight sweep (w_within -> baseline / personal shared)')
    for w, row in result['descriptive_weight_sweep_not_for_selection'].items():
        print(w, {a: round(100 * v, 2) for a, v in row.items()})


if __name__ == '__main__':
    main()
