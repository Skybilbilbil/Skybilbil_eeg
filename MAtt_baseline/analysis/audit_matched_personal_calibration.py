"""冻结同成员共享融合：本人谱与普通个人类别偏置、平均谱、错配谱的输出校正。"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from audit_common_personal_closure import RES, SUBJECTS, changes, predictions_metrics
from exp_mixopt_d12 import DATA, ROOT, bp, cov_tn, logvec
from exp_individual_ratio_spectrum import covariance, revised_probability, spectral_score
from alignment import apply_ea_to_numpy, compute_ea_matrix_from_numpy

OUT = RES / 'matched_personal_calibration'
MEASURE = RES / 'shared_fusion_spectrum'
GAINS = (0., .25, .5, 1., 2.)
SPECTRA = ('personal', 'pooled', 'donor')
ARMS = ('baseline', 'ordinary', *SPECTRA)


def files_hash(paths):
    return {str(p.resolve().relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def save(name, data):
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def classic_features(x):
    return logvec(cov_tn(bp(x.astype(np.float32))[:, :, 124:562]))


def class_bias(probability, labels):
    # 带一单位平滑的观察类别频数 / 模型期望类别频数，偏置在对数概率尺度上。
    bias = np.log((1 + np.bincount(labels, minlength=4)) / (1 + probability.sum(0)))
    return bias - bias.mean()


def select(p, score, y):
    loss = {}
    for g in GAINS:
        fitted = revised_probability(p, score, g)
        loss[g] = float(-np.log(np.maximum(fitted[np.arange(len(y)), y], 1e-15)).mean())
    selected = next(g for g in GAINS if loss[g] <= min(loss.values()) + 1e-7)
    return {'gain': selected, 'validation_nll': loss}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=[42], required=True)
    seed = parser.parse_args().seed
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'freeze.json').exists(), '已有结果，不覆盖'
    mats = {s: (DATA / f'BCIC_{s}_T.mat', DATA / f'BCIC_{s}_E.mat') for s in SUBJECTS}
    models = [RES / folder / f'pred_{seed}.npz' for folder in ('mixopt_d12', 'mixopt_d18pred')]
    spectra = [MEASURE / f'{s}_measurement.npz' for s in SUBJECTS]
    strict = RES / 'common_personal_closure/strict_fusion.json'
    script_paths = [Path(__file__), *(Path(__file__).with_name(n) for n in
                    ('exp_individual_ratio_spectrum.py', 'exp_mixopt_d12.py', 'audit_common_personal_closure.py')),
                    ROOT / 'preprocess/alignment.py']
    sources = [*script_paths, *models, *spectra, strict, *(p for pair in mats.values() for p in pair)]
    hashes = files_hash(sources)
    ref = json.loads(strict.read_text(encoding='utf-8'))
    w = ref['T_selected_deep_weight']
    assert w == .7
    order = np.random.default_rng(seed).permutation(2592)
    iva, itr = order[:388], order[388:]
    t, e_features, originals, y_t = [], [], [], []
    for s, (ta, ea) in mats.items():
        data = loadmat(ta, variable_names=['x_train', 'y_train'])
        x, y = data['x_train'], data['y_train'].ravel().astype(int)
        # 转导 EA 保持与严格融合完全一致；此阶段只读取 E 信号，不读 E 标签。
        z = loadmat(ea, variable_names=['x_test'])['x_test']
        both = np.concatenate([x, z]).astype(np.float64)
        aligned = apply_ea_to_numpy(both, compute_ea_matrix_from_numpy(both))
        t.append(aligned[:288]); e_features.append(aligned[288:]); originals.append(x); y_t.append(y)
    y_t = np.concatenate(y_t)
    xt = classic_features(np.concatenate(t))
    mean, scale = xt[itr].mean(0), xt[itr].std(0) + 1e-6
    classic = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit((xt[itr]-mean)/scale, y_t[itr])
    np.testing.assert_array_equal(classic.classes_, np.arange(4))
    val_rows = []
    for path in models:
        with np.load(path) as q:
            np.testing.assert_array_equal(q['yva'], y_t[iva]); val_rows.append(q['p_d_va'].astype(float))
    pv = w * np.mean(val_rows, axis=0) + (1-w) * classic.predict_proba((xt[iva]-mean)/scale)
    assert int((pv.argmax(1) == y_t[iva]).sum()) == ref['validation_correct_count']['0.70']
    rng = np.random.default_rng(seed)
    selection, measurements = {}, []
    for i, (name, spec) in enumerate(zip(SUBJECTS, spectra)):
        with np.load(spec) as f:
            m = dict(f)
        rows = np.flatnonzero(iva // 288 == i)
        loc = iva[rows] % 288
        np.testing.assert_array_equal(rows, m['rows'])
        np.testing.assert_array_equal(loc, m['validation'])
        np.testing.assert_array_equal(np.setdiff1d(np.arange(288), loc), m['training'])
        cov = covariance(originals[i][loc, :, 124:562])
        p, y = pv[rows], y_t[iva[rows]]
        # 两半交叉拟合普通偏置，增益选择只用各试次的折外分数；最终偏置在整个个人 T 验证折重估。
        fold = rng.permutation(len(loc)) % 2
        amplitudes = {'ordinary': np.empty((len(y), 4))}
        for k in (0, 1):
            amplitudes['ordinary'][fold == k] = class_bias(p[fold != k], y[fold != k])
        amplitudes.update({arm: spectral_score(cov, m['basis'], m[arm]) / m['scale'] for arm in SPECTRA})
        selection[name] = {'n_T_validation': len(loc), 'fold': fold.tolist(),
                           'frozen_ordinary_bias': class_bias(p, y).tolist(),
                           'arms': {k: select(p, q, y) for k, q in amplitudes.items()},
                           'descriptive_half_gains': {k: [select(p[fold == j], q[fold == j], y[fold == j])['gain']
                                                          for j in (0, 1)] for k, q in amplitudes.items()}}
        measurements.append(m)
    frozen = {'seed': seed, 'weight': w, 'gain_grid': GAINS, 'gain_rule': 'T NLL; ties favor smaller gain',
              'T_train_count': len(itr), 'T_validation_count': len(iva), 'source_sha256': hashes,
              'scope': 'One ordinary correction (class-specific constant biases); same gain grid, not equal general function capacity. Spectrum arms share recipient basis and use training-fold measurements. All decisions use only T labels and the same frozen deep members plus one T-fit classic model on T and E. E EEG inputs also used without labels for EA; E historically reused.',
              'per_subject': selection}
    save('freeze.json', frozen)
    freeze_hash = hashlib.sha256((OUT / 'freeze.json').read_bytes()).hexdigest()
    pe_deep, scores = [], {k: [] for k in ARMS}
    ye = np.concatenate([loadmat(p, variable_names=['y_test'])['y_test'].ravel().astype(int) for _, p in mats.values()])
    for path in models:
        with np.load(path) as q:
            np.testing.assert_array_equal(q['yte'], ye)
            np.testing.assert_array_equal(q['sb'], np.repeat(np.arange(9), 288))
            pe_deep.append(q['p_deep'].astype(float))
    pe = w*np.mean(pe_deep, axis=0) + (1-w)*classic.predict_proba((classic_features(np.concatenate(e_features))-mean)/scale)
    assert predictions_metrics({'fused': pe}, ye)['fused'] == ref['E']['fused']
    for i, name in enumerate(SUBJECTS):
        score = selection[name]
        base = pe[i*288:(i+1)*288]
        scores['baseline'].append(base)
        m = measurements[i]
        e_file = mats[name][1]
        cov = covariance(loadmat(e_file, variable_names=['x_test'])['x_test'][:, :, 124:562])
        ordinary = np.broadcast_to(score['frozen_ordinary_bias'], base.shape)
        for arm in ARMS[1:]:
            x = ordinary if arm == 'ordinary' else spectral_score(cov, m['basis'], m[arm]) / m['scale']
            scores[arm].append(revised_probability(base, x, score['arms'][arm]['gain']))
    predictions = {k: np.concatenate(v) for k, v in scores.items()}
    result = {'freeze_sha256': freeze_hash, 'extra_deep_training': 0, 'extra_classic_fits': 1,
              'methods': predictions_metrics(predictions, ye), 'comparisons': {},
              'each_arm_vs_baseline': {a: changes(predictions[a], pe, ye) for a in ARMS[1:]}}
    signs = np.array(list(itertools.product((-1, 1), repeat=9)))
    for arm in ('baseline', 'ordinary', 'pooled', 'donor'):
        row = changes(predictions['personal'], predictions[arm], ye)
        net = np.array(list(row['per_subject_net'].values()))
        row['p_subject_exact_flip'] = float((np.abs(signs @ net) >= abs(net.sum())).mean())
        result['comparisons'][f'personal_vs_{arm}'] = row
    corrected = 0.
    for i, row in enumerate(sorted(result['comparisons'].values(), key=lambda p: p['p_subject_exact_flip'])):
        corrected = max(corrected, min(1., (4-i)*row['p_subject_exact_flip']))
        row['p_Holm4'] = corrected
    assert files_hash(sources) == hashes
    assert hashlib.sha256((OUT / 'freeze.json').read_bytes()).hexdigest() == freeze_hash
    save('results.json', result)
    np.savez_compressed(OUT / 'E_predictions.npz', labels=ye, **predictions)
    print('E accuracy', {k: round(100*v['accuracy'],4) for k, v in result['methods'].items()})
    for k, v in result['comparisons'].items():
        print(k, v['delta_pp'], v['p_subject_exact_flip'], v['p_Holm4'], v['wins'], v['losses'])
    print('Gain decisions', {s: {k: q['gain'] for k,q in u['arms'].items()} for s,u in selection.items()})


if __name__ == '__main__':
    main()
