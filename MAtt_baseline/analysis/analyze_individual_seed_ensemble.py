"""逐人原版MAtt的三seed概率集成，零训练，只读已保存的E概率。

参照 = 各人按T验证NLL选一个seed（74.8843%，all9_summary.json）。
集成无需任何选择：同一人 seed42/2024/7 的 original 臂概率等权平均。
次要（描述性）：original + individual_csp + shuffled_csp 共9个成员等权平均。
这是通用技巧，增益不计入个人差异材料的贡献。
"""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'MAtt_baseline/results/individual_csp_init'
OUT = ROOT / 'MAtt_baseline/results/individual_seed_ensemble'
SUBJECTS = tuple(range(1, 10))
SEEDS = (42, 2024, 7)
LOW = np.array([s in (2, 4, 5, 6) for s in SUBJECTS])


def load(arm, seed):
    rows, labels = [], []
    for s in SUBJECTS:
        d = np.load(SRC / f'S{s:02d}_{arm}_s{seed}_test.npz')
        rows.append(d['probability'].astype(np.float64))
        labels.append(d['labels'])
    return np.stack(rows), np.stack(labels)          # (9,288,4), (9,288)


def per_person(probability, labels):
    return (probability.argmax(-1) == labels).mean(1)   # (9,)


def report(accuracy):
    return {'accuracy': float(accuracy.mean()), 'low4': float(accuracy[LOW].mean()),
            'high5': float(accuracy[~LOW].mean()),
            'per_subject': {f'S{s:02d}': float(a) for s, a in zip(SUBJECTS, accuracy)}}


def compare(correct, reference):
    """correct/reference: (9,288) 逐试次是否判对。"""
    diff = correct.astype(float).mean(1) - reference.astype(float).mean(1)
    signs = np.array(list(itertools.product((-1., 1.), repeat=9)))
    p = float((np.abs((signs * diff).mean(1)) >= abs(diff.mean()) - 1e-12).mean())
    wins, losses = int((correct & ~reference).sum()), int((reference & ~correct).sum())
    # 试次层面配对bootstrap：按人分层重采样288个试次，九人等权。
    rng = np.random.default_rng(0)
    delta = correct.astype(float) - reference.astype(float)
    boot = np.array([np.mean([rng.choice(delta[i], 288).mean() for i in range(9)]) for _ in range(2000)])
    return {'delta_pp': 100 * float(diff.mean()), 'subject_delta_pp': (100 * diff).tolist(),
            'low4_delta_pp': 100 * float(diff[LOW].mean()), 'high5_delta_pp': 100 * float(diff[~LOW].mean()),
            'subjects_up_down_tie': [int((diff > 1e-12).sum()), int((diff < -1e-12).sum()), int((np.abs(diff) <= 1e-12).sum())],
            'subject_signflip_p': p, 'wins': wins, 'losses': losses,
            'exploratory_mcnemar_p': float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.,
            'paired_bootstrap95_pp': [100 * float(np.percentile(boot, 2.5)), 100 * float(np.percentile(boot, 97.5))]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    originals = {seed: load('original', seed) for seed in SEEDS}
    labels = originals[42][1]
    for p, y in originals.values():
        np.testing.assert_array_equal(y, labels)
    # 复现既有读数：seed42 73.9198%，T验证选seed 74.8843%。
    summary = json.loads((SRC / 'all9_summary.json').read_text())
    chosen = summary['validation_selected']['original']['seeds']
    selected = np.stack([originals[chosen[f'S{s:02d}']][0][i] for i, s in enumerate(SUBJECTS)])
    np.testing.assert_allclose(per_person(originals[42][0], labels).mean(), .739198, atol=1e-6)
    np.testing.assert_allclose(per_person(selected, labels).mean(), summary['validation_selected']['original']['accuracy'], atol=1e-12)

    ensemble = np.mean([originals[s][0] for s in SEEDS], axis=0)
    members9 = [originals[s][0] for s in SEEDS]
    for arm in ('individual_csp', 'shuffled_csp'):
        for seed in SEEDS:
            p, y = load(arm, seed)
            np.testing.assert_array_equal(y, labels)
            members9.append(p)
    ensemble9 = np.mean(members9, axis=0)

    correct = lambda p: p.argmax(-1) == labels
    result = {
        'protocol': '同一人original臂seed42/2024/7等权概率平均；零训练，无任何选择；参照为T验证选seed；通用技巧单独登记。',
        'methods': {'seed42': report(per_person(originals[42][0], labels)),
                    'seed2024': report(per_person(originals[2024][0], labels)),
                    'seed7': report(per_person(originals[7][0], labels)),
                    'T_validation_selected_seed': report(per_person(selected, labels)),
                    'ensemble3_original': report(per_person(ensemble, labels)),
                    'ensemble9_secondary': report(per_person(ensemble9, labels))},
        'primary_ensemble3_vs_T_validation_selected': compare(correct(ensemble), correct(selected)),
        'ensemble3_vs_seed42': compare(correct(ensemble), correct(originals[42][0])),
        'secondary_ensemble9_vs_T_validation_selected': compare(correct(ensemble9), correct(selected)),
        'seed_mean_single_accuracy': float(np.mean([per_person(originals[s][0], labels).mean() for s in SEEDS])),
        'scope': '历史E已被多轮查看，探索性；三seed共用同一批E试次。',
    }
    (OUT / 'individual_seed_ensemble.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    for name, row in result['methods'].items():
        print(f"{name:28s} {100 * row['accuracy']:.4f}  low4 {100 * row['low4']:.2f}  high5 {100 * row['high5']:.2f}")
    for key in ('primary_ensemble3_vs_T_validation_selected', 'ensemble3_vs_seed42', 'secondary_ensemble9_vs_T_validation_selected'):
        r = result[key]
        print(key, f"{r['delta_pp']:+.4f}pp", 'up/down/tie', r['subjects_up_down_tie'], 'signflip p', round(r['subject_signflip_p'], 4),
              'McNemar', r['wins'], r['losses'], round(r['exploratory_mcnemar_p'], 4), 'boot95', [round(x, 2) for x in r['paired_bootstrap95_pp']])
        print('   per subject', [round(x, 2) for x in r['subject_delta_pp']])


if __name__ == '__main__':
    main()
