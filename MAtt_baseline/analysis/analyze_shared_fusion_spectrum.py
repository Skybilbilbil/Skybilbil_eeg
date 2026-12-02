"""个人M谱校正加到论文v21完整共享融合（64.93%）上，零神经网络训练。

输入只用已保存的六支深度概率与经典概率（mixopt_d12 / mixopt_d18pred），
基础预测 p = .7*mean(6支深度) + .3*经典。
  calibrate : 只用T。验证折 = seed42 的388条（与融合权重选择同一折）；
              每人的M谱/空间基只在该人T训练折（去掉这388条）上估计；
              增益在{0,.25,.5,1,2}按该折融合概率的CE选，全部冻结。
  evaluate  : 校验哈希后读E。主比较 = 本人谱校正后融合 对 未校正融合；
              控制 = 他人平均谱 / 循环他人谱 / 全1谱（同一本人空间基、同一增益网格）。
次要（描述性）：只校正深度族再按.7/.3融合经典。
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import binomtest

from exp_individual_ratio_spectrum import covariance, measure, spectral_score, revised_probability

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'MAtt_baseline/results'
DATA = ROOT / 'saved_data/matt_official_data/data/BCICIV_2a_mat'
OUT = RES / 'shared_fusion_spectrum'
NPZ = [RES / 'mixopt_d12' / f'pred_{s}.npz' for s in (42, 2024, 7)] + \
      [RES / 'mixopt_d18pred' / f'pred_{s}.npz' for s in (42, 2024, 7)]
REFERENCE = RES / 'report_guided_transfer/shared_ensemble_reference_predictions.npz'
SUBJECTS = tuple(range(1, 10))
GAINS = (0., .25, .5, 1., 2.)
W = .70
ARMS = ('personal', 'pooled', 'donor', 'flat')
TARGETS = ('fused', 'family')
LOW = np.array([s in (2, 4, 5, 6) for s in SUBJECTS])


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def load(subject, part):
    key = {'T': ('x_train', 'y_train'), 'E': ('x_test', 'y_test')}[part]
    data = loadmat(DATA / f'BCIC_S{subject:02d}_{part}.mat', variable_names=list(key))
    return data[key[0]].astype(np.float64), data[key[1]].reshape(-1).astype(np.int64)


def loss(probability, labels):
    return float(-np.log(np.maximum(probability[np.arange(len(labels)), labels], 1e-15)).mean())


def validation_fold():
    """seed42的388条验证折：原脚本 default_rng(42).permutation(2592)[:388]。"""
    return np.random.default_rng(42).permutation(2592)[:388]


def sources():
    return [Path(__file__), Path(__file__).with_name('exp_individual_ratio_spectrum.py')]


def inputs():
    files = list(NPZ) + [REFERENCE]
    for s in SUBJECTS:
        files += [DATA / f'BCIC_S{s:02d}_T.mat', DATA / f'BCIC_S{s:02d}_E.mat']
    return files


def calibrate():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'selection.json').exists(), '已有冻结选择，请使用evaluate阶段'
    T = {s: load(s, 'T') for s in SUBJECTS}
    labels_all = np.concatenate([T[s][1] for s in SUBJECTS])
    iva = validation_fold()
    d12, d18 = np.load(NPZ[0]), np.load(NPZ[3])
    np.testing.assert_array_equal(labels_all[iva], d12['yva'])
    np.testing.assert_array_equal(labels_all[iva], d18['yva'])
    np.testing.assert_allclose(d12['p_c_va'], d18['p_c_va'], atol=1e-9)
    family_va = (d12['p_d_va'].astype(np.float64) + d18['p_d_va'].astype(np.float64)) / 2
    base_va = {'family': family_va, 'fused': W * family_va + (1 - W) * d12['p_c_va']}

    measured = {}
    for i, s in enumerate(SUBJECTS):
        values, labels = T[s]
        rows = np.where(iva // 288 == i)[0]
        val_local = iva[rows] % 288
        training = np.setdiff1d(np.arange(288), val_local)
        cov, _, spectrum, basis = measure(values[..., 124:562], labels, training)
        scale = max(float(spectral_score(cov, basis, spectrum)[training].std()), 1e-12)
        measured[s] = dict(cov=cov, spectrum=spectrum, basis=basis, scale=scale, rows=rows,
                           val_local=val_local, training=training, labels=labels)
    selection = {}
    for i, s in enumerate(SUBJECTS):
        m = measured[s]
        spectra = {'personal': m['spectrum'],
                   'pooled': np.exp(np.mean([np.log(measured[o]['spectrum']) for o in SUBJECTS if o != s], axis=0)),
                   'donor': measured[s % 9 + 1]['spectrum'],
                   'flat': np.ones_like(m['spectrum'])}
        np.savez(OUT / f'S{s:02d}_measurement.npz', **spectra, basis=m['basis'], scale=m['scale'],
                 training=m['training'], validation=m['val_local'], rows=m['rows'])
        labels_val = m['labels'][m['val_local']]
        for arm, spectrum in spectra.items():
            score = spectral_score(m['cov'][m['val_local']], m['basis'], spectrum) / m['scale']
            for target in TARGETS:
                base = base_va[target][m['rows']]
                curve = {str(g): loss(revised_probability(base, score, g), labels_val) for g in GAINS}
                minimum = min(curve.values())
                gain = next(g for g in GAINS if curve[str(g)] <= minimum + 1e-7)
                selection[f'S{s:02d}_{target}_{arm}'] = {'gain': gain, 'val_loss': curve[str(gain)],
                                                         'val_n': int(len(labels_val)), 'curve': curve}
        print(f'S{s:02d} val_n={len(m["val_local"])} train_n={len(m["training"])} fused gains',
              {a: selection[f'S{s:02d}_fused_{a}']['gain'] for a in ARMS}, flush=True)
    write_json(OUT / 'selection.json', selection)
    write_json(OUT / 'protocol.json', {
        'date': '2026-11-19', 'extra_neural_training': 0, 'subjects': SUBJECTS,
        'base': 'p=.7*mean(6 deep branches)+.3*classic, reproduces 64.9306% on E',
        'validation_fold': 'seed42 default_rng(42).permutation(2592)[:388], same fold used to pick fusion weight; gains use the two seed42 branches (d12,d18) fused val probabilities',
        'material': 'class covariance ratio M spectra + generalized eigenbasis on each persons T trials outside the 388 validation trials, raw official 124:562',
        'score': 'Gaussian covariance pairwise log-likelihood, amplitude profiled out, divided by personal training score SD (same operator as shared_spectrum_adapter)',
        'controls': 'same personal basis; other8 mean log spectrum; cyclic next-person spectrum; flat spectrum',
        'gain_grid': GAINS, 'gain_rule': 'min validation CE, ties within 1e-7 favor smaller',
        'primary': 'personal-calibrated fused vs uncalibrated fused, nine-person signflip; controls Holm4',
        'secondary': 'family-level calibration then .7/.3 with classic, descriptive',
        'limits': 'E reused historically; branches seed2024/7 trained on folds containing some of the 388 trials, gains use only the seed42 branches',
        'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in sources()}})
    write_json(OUT / 'input_sha256.json', {str(p.relative_to(ROOT)): digest(p) for p in
                                          inputs() + [OUT / 'selection.json', *sorted(OUT.glob('S*_measurement.npz'))]})


def compare(probabilities, labels):
    result = {'methods': {}, 'comparisons': {}}
    for name, p in probabilities.items():
        correct = (p.argmax(1) == labels).reshape(9, 288)
        result['methods'][name] = {'accuracy': float(correct.mean()), 'low4': float(correct[LOW].mean()),
                                   'high5': float(correct[~LOW].mean()),
                                   'per_subject': {f'S{s:02d}': float(r.mean()) for s, r in zip(SUBJECTS, correct)}}
    signs = np.array(list(itertools.product((-1., 1.), repeat=9)))
    actual = probabilities['personal'].argmax(1) == labels
    for control in ('baseline', 'pooled', 'donor', 'flat'):
        reference = probabilities[control].argmax(1) == labels
        diff = (actual.astype(float) - reference.astype(float)).reshape(9, 288).mean(1)
        p = float((np.abs((signs * diff).mean(1)) >= abs(diff.mean()) - 1e-12).mean())
        wins, losses = int((actual & ~reference).sum()), int((reference & ~actual).sum())
        result['comparisons'][control] = {
            'delta_pp': 100 * float(diff.mean()), 'subject_delta_pp': (100 * diff).tolist(),
            'low4_delta_pp': 100 * float(diff[LOW].mean()), 'high5_delta_pp': 100 * float(diff[~LOW].mean()),
            'subjects_up_down_tie': [int((diff > 1e-12).sum()), int((diff < -1e-12).sum()), int((np.abs(diff) <= 1e-12).sum())],
            'subject_signflip_p': p, 'wins': wins, 'losses': losses,
            'exploratory_mcnemar_p': float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.}
    previous = 0.
    for rank, control in enumerate(sorted(result['comparisons'], key=lambda a: result['comparisons'][a]['subject_signflip_p'])):
        previous = max(previous, min(1., (4 - rank) * result['comparisons'][control]['subject_signflip_p']))
        result['comparisons'][control]['subject_Holm4_p'] = previous
    return result


def evaluate():
    frozen = json.loads((OUT / 'input_sha256.json').read_text())
    for name, expected in frozen.items():
        assert digest(ROOT / name) == expected, name
    for name, expected in json.loads((OUT / 'protocol.json').read_text())['source_sha256'].items():
        assert digest(ROOT / name) == expected, name
    selection = json.loads((OUT / 'selection.json').read_text())
    assert len(selection) == 9 * len(TARGETS) * len(ARMS)

    branches = [np.load(p) for p in NPZ]
    family = np.mean([b['p_deep'].astype(np.float64) for b in branches], 0)
    classic = np.mean([b['p_cls'].astype(np.float64) for b in branches], 0)
    fused = W * family + (1 - W) * classic
    labels = branches[0]['yte']
    subject_id = branches[0]['sb']
    np.testing.assert_array_equal(subject_id, np.repeat(np.arange(9), 288))
    reference = np.load(REFERENCE)
    np.testing.assert_allclose(fused, reference['probability'], atol=1e-6)
    baseline_accuracy = float((fused.argmax(1) == labels).mean())
    np.testing.assert_allclose(baseline_accuracy, .649306, atol=1e-6)

    outputs = {t: {arm: [] for arm in ('baseline', *ARMS)} for t in TARGETS}
    for i, s in enumerate(SUBJECTS):
        values, y = load(s, 'E')
        block = slice(i * 288, (i + 1) * 288)
        np.testing.assert_array_equal(y, labels[block])
        measured = np.load(OUT / f'S{s:02d}_measurement.npz')
        score_cache = {arm: spectral_score(covariance(values[..., 124:562]), measured['basis'], measured[arm]) / measured['scale']
                       for arm in ARMS}
        np.testing.assert_allclose(score_cache['flat'], 0, atol=0)
        for target in TARGETS:
            outputs[target]['baseline'].append(fused[block])
            for arm in ARMS:
                gain = selection[f'S{s:02d}_{target}_{arm}']['gain']
                if target == 'fused':
                    p = revised_probability(fused[block], score_cache[arm], gain)
                else:
                    p = W * revised_probability(family[block], score_cache[arm], gain) + (1 - W) * classic[block]
                assert np.isfinite(p).all()
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                outputs[target][arm].append(p)
    results = {'protocol': json.loads((OUT / 'protocol.json').read_text()), 'selection': selection}
    for target in TARGETS:
        results[target] = compare({a: np.concatenate(p) for a, p in outputs[target].items()}, labels)
        np.savez(OUT / f'{target}_predictions.npz', **{a: np.concatenate(p) for a, p in outputs[target].items()}, labels=labels)
    write_json(OUT / 'shared_fusion_spectrum.json', results)
    write_json(OUT / 'verification.json', {
        'baseline_E_accuracy_reproduced': baseline_accuracy,
        'fused_probability_vs_reference_cache_max_error': float(np.abs(fused - reference['probability']).max()),
        'flat_spectrum_gives_zero_score': True, 'new_neural_training': 0,
        'all_frozen_input_and_source_hashes_unchanged_before_E': True})
    for target in TARGETS:
        print('=====', target)
        for name, row in results[target]['methods'].items():
            print(f"{name:9s} {100 * row['accuracy']:.4f}  low4 {100 * row['low4']:.2f}  high5 {100 * row['high5']:.2f}")
        for control, r in results[target]['comparisons'].items():
            print(f"personal vs {control:8s} {r['delta_pp']:+.4f}pp up/down/tie {r['subjects_up_down_tie']} "
                  f"signflip p {r['subject_signflip_p']:.4f} Holm4 {r['subject_Holm4_p']:.4f} McNemar {r['wins']}/{r['losses']} p {r['exploratory_mcnemar_p']:.4f}")
        print('   per subject delta vs baseline', [round(x, 2) for x in results[target]['comparisons']['baseline']['subject_delta_pp']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('calibrate', 'evaluate'), required=True)
    args = parser.parse_args()
    {'calibrate': calibrate, 'evaluate': evaluate}[args.stage]()
