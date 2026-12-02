"""个人M谱校正加到被试内原版MAtt三seed集成上，零训练。

被试内口径：官方128Hz、作者438点([124:562])、无额外EA，T252训练/36验证(各人S0X_split.npz)，E288。
增益在{0,.25,.5,1,2}按该人T的36条验证折CE选(三seed验证概率取平均，验证折未参与这三支的训练)；
M谱与空间基只在该人T训练252条上估计。选择先落盘再读E。
对照：他人平均谱/循环他人谱/全1谱，同一本人空间基、同一增益网格。
"""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import binomtest

from exp_individual_ratio_spectrum import covariance, measure, spectral_score, revised_probability

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'MAtt_baseline/results'
SRC = RES / 'individual_csp_init'
DATA = ROOT / 'saved_data/matt_official_data/data/BCICIV_2a_mat'
OUT = RES / 'within_ensemble_spectrum'
SUBJECTS = tuple(range(1, 10))
SEEDS = (42, 2024, 7)
GAINS = (0., .25, .5, 1., 2.)
ARMS = ('personal', 'pooled', 'donor', 'flat')
LOW = np.array([s in (2, 4, 5, 6) for s in SUBJECTS])
TARGETS = ('ensemble3', 'selected_seed')


def loss(p, y):
    return float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-15)).mean())


def compare(prob, ref, labels):
    correct, base = prob.argmax(-1) == labels, ref.argmax(-1) == labels
    diff = correct.mean(1) - base.mean(1)
    signs = np.array(list(itertools.product((-1., 1.), repeat=9)))
    p = float((np.abs((signs * diff).mean(1)) >= abs(diff.mean()) - 1e-12).mean())
    wins, losses = int((correct & ~base).sum()), int((base & ~correct).sum())
    return {'delta_pp': 100 * float(diff.mean()), 'subject_delta_pp': (100 * diff).tolist(),
            'low4_delta_pp': 100 * float(diff[LOW].mean()), 'high5_delta_pp': 100 * float(diff[~LOW].mean()),
            'subjects_up_down_tie': [int((diff > 1e-12).sum()), int((diff < -1e-12).sum()), int((np.abs(diff) <= 1e-12).sum())],
            'subject_signflip_p': p, 'wins': wins, 'losses': losses,
            'exploratory_mcnemar_p': float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((SRC / 'all9_summary.json').read_text())['validation_selected']['original']['seeds']
    measured, labels_T = {}, {}
    for s in SUBJECTS:
        data = loadmat(DATA / f'BCIC_S{s:02d}_T.mat', variable_names=['x_train', 'y_train'])
        values, labels = data['x_train'].astype(np.float64), data['y_train'].reshape(-1).astype(np.int64)
        split = np.load(SRC / f'S{s:02d}_split.npz')
        cov, _, spectrum, basis = measure(values[..., 124:562], labels, split['training'])
        scale = max(float(spectral_score(cov, basis, spectrum)[split['training']].std()), 1e-12)
        measured[s] = dict(spectrum=spectrum, basis=basis, scale=scale, cov=cov, validation=split['validation'], labels=labels)

    selection, val_base = {}, {}
    for s in SUBJECTS:
        m = measured[s]
        yv = m['labels'][m['validation']]
        runs = [np.load(SRC / f'S{s:02d}_original_s{seed}_validation.npy').astype(np.float64) for seed in SEEDS]
        for r in runs:
            np.testing.assert_allclose(r.sum(1), 1, atol=1e-5)
        base = {'ensemble3': np.mean(runs, axis=0), 'selected_seed': runs[SEEDS.index(chosen[f'S{s:02d}'])]}
        spectra = {'personal': m['spectrum'],
                   'pooled': np.exp(np.mean([np.log(measured[o]['spectrum']) for o in SUBJECTS if o != s], axis=0)),
                   'donor': measured[s % 9 + 1]['spectrum'], 'flat': np.ones_like(m['spectrum'])}
        m['spectra'] = spectra
        score_v = {a: spectral_score(m['cov'][m['validation']], m['basis'], sp) / m['scale'] for a, sp in spectra.items()}
        for target in TARGETS:
            for arm in ARMS:
                curve = {str(g): loss(revised_probability(base[target], score_v[arm], g), yv) for g in GAINS}
                minimum = min(curve.values())
                gain = next(g for g in GAINS if curve[str(g)] <= minimum + 1e-7)
                selection[f'S{s:02d}_{target}_{arm}'] = {'gain': gain, 'val_ce': curve[str(gain)], 'val_ce_at_gain0': curve['0.0'],
                                                         'val_n': int(len(yv))}
        print(f'S{s:02d}', {t: {a: selection[f"S{s:02d}_{t}_{a}"]['gain'] for a in ('personal', 'pooled')} for t in TARGETS}, flush=True)
    (OUT / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')

    outputs = {t: {a: [] for a in ('baseline', *ARMS)} for t in TARGETS}
    labels_E = []
    for s in SUBJECTS:
        m = measured[s]
        data = loadmat(DATA / f'BCIC_S{s:02d}_E.mat', variable_names=['x_test', 'y_test'])
        values, y = data['x_test'].astype(np.float64), data['y_test'].reshape(-1).astype(np.int64)
        labels_E.append(y)
        cov_E = covariance(values[..., 124:562])
        runs = {seed: np.load(SRC / f'S{s:02d}_original_s{seed}_test.npz') for seed in SEEDS}
        for r in runs.values():
            np.testing.assert_array_equal(r['labels'], y)
        base = {'ensemble3': np.mean([r['probability'].astype(np.float64) for r in runs.values()], axis=0),
                'selected_seed': runs[chosen[f'S{s:02d}']]['probability'].astype(np.float64)}
        score_E = {a: spectral_score(cov_E, m['basis'], sp) / m['scale'] for a, sp in m['spectra'].items()}
        for target in TARGETS:
            outputs[target]['baseline'].append(base[target])
            for arm in ARMS:
                outputs[target][arm].append(revised_probability(base[target], score_E[arm], selection[f'S{s:02d}_{target}_{arm}']['gain']))
    labels = np.stack(labels_E)
    results = {'extra_neural_training': 0, 'selection': selection}
    for target in TARGETS:
        probs = {a: np.stack(p) for a, p in outputs[target].items()}
        acc = {a: (p.argmax(-1) == labels).mean(1) for a, p in probs.items()}
        results[target] = {
            'methods': {a: {'accuracy': float(v.mean()), 'low4': float(v[LOW].mean()), 'high5': float(v[~LOW].mean()),
                            'per_subject': {f'S{s:02d}': float(x) for s, x in zip(SUBJECTS, v)}} for a, v in acc.items()},
            'comparisons': {c: compare(probs['personal'], probs[c], labels) for c in ('baseline', 'pooled', 'donor', 'flat')}}
        print('=====', target)
        for a, r in results[target]['methods'].items():
            print(f"{a:9s} {100 * r['accuracy']:.4f}  low4 {100 * r['low4']:.2f}  high5 {100 * r['high5']:.2f}")
        for c, r in results[target]['comparisons'].items():
            print(f"personal vs {c:8s} {r['delta_pp']:+.4f}pp up/down/tie {r['subjects_up_down_tie']} signflip p {r['subject_signflip_p']:.4f} "
                  f"McNemar {r['wins']}/{r['losses']} p {r['exploratory_mcnemar_p']:.4f}")
        print('   per subject delta vs baseline', [round(x, 2) for x in results[target]['comparisons']['baseline']['subject_delta_pp']])
    (OUT / 'within_ensemble_spectrum.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
