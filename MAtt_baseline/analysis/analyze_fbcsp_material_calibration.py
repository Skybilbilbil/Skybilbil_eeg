"""FBCSP启发的T日内校准参照，隔离个人静息IAF频带定位的作用。

九个频带、逐带个人OVR-CSP、每类互信息选4对共8维、四支二类收缩LDA。
固定/本人/他人仅替换8-12Hz这一带的中心，其余八带相同。
三折OOF中的IAF、CSP、特征选择及LDA均在相应训练部分重估。
"""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.special import expit
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold

from exp_individual_csp_init import ROOT, SUBJECTS, load_training, spatial_directions, write_json
from exp_report_mu_prior import alpha_peak

OUT = ROOT / 'MAtt_baseline/results/fbcsp_material_calibration'
BANDS = np.array([(low, low + 4) for low in range(4, 40, 4)], dtype=float)
ARMS = ('fixed_bank', 'personal_alpha', 'donor_alpha')


def fit_bank(values, labels, training, center, seed):
    bands = BANDS.copy()
    bands[1] = center + np.array([-2., 2.])
    filters = np.stack([butter(4, band, fs=128, btype='bandpass', output='sos') for band in bands])
    features, directions = [], []
    for coefficients in filters:
        filtered = sosfiltfilt(coefficients, values.astype(np.float64), axis=-1)
        spatial = spatial_directions(filtered[training], labels[training])[:16]
        directions.append(spatial)
        projected = np.einsum('kc,nct->nkt', spatial, filtered)
        variance = projected.var(-1).reshape(len(values), 4, 4)
        # 每个OVR的4个CSP输出按总方差归一，再取log方差特征。
        features.append(np.log(np.maximum(variance / variance.sum(-1, keepdims=True), 1e-20))
                        .reshape(len(values), 16))
    features = np.concatenate(features, axis=1)
    indices = np.arange(features.shape[1]).reshape(9, 4, 4)
    bundle = {'filters': filters, 'directions': np.stack(directions), 'bands': bands,
              'selected': [], 'mean': [], 'scale': [], 'coefficient': [], 'intercept': [], 'MI': []}
    scores = []
    for label in range(4):
        columns = indices[:, label, :].reshape(-1)
        binary_labels = (labels == label).astype(int)
        relevance = mutual_info_classif(features[training][:, columns], binary_labels[training], random_state=seed)
        groups = np.arange(36).reshape(-1, 4)
        # 各OVR分别选4对，三臂每支二分类器均为8维。
        pairs = np.stack((groups[:, [0, 3]], groups[:, [1, 2]]), axis=1).reshape(-1, 2)
        ranking = np.argsort(-relevance[pairs].max(1), kind='stable')
        selected = columns[pairs[ranking[:4]].reshape(-1)]
        mean = features[training][:, selected].mean(0)
        scale = features[training][:, selected].std(0) + 1e-6
        normalized = (features[:, selected] - mean) / scale
        classifier = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
        classifier.fit(normalized[training], binary_labels[training])
        scores.append(classifier.predict_proba(normalized)[:, 1])
        for name, value in [('selected', selected), ('mean', mean), ('scale', scale),
                            ('coefficient', classifier.coef_[0]), ('intercept', classifier.intercept_[0]),
                            ('MI', relevance)]:
            bundle[name].append(value)
    for name in ('selected', 'mean', 'scale', 'coefficient', 'intercept', 'MI'):
        bundle[name] = np.stack(bundle[name])
    scores = np.stack(scores, axis=1)
    return scores / scores.sum(1, keepdims=True), bundle


def predict_bundle(values, bundle):
    features = []
    for coefficients, spatial in zip(bundle['filters'], bundle['directions']):
        filtered = sosfiltfilt(coefficients.copy(), values.astype(np.float64), axis=-1)
        projected = np.einsum('kc,nct->nkt', spatial, filtered)
        variance = projected.var(-1).reshape(len(values), 4, 4)
        features.append(np.log(np.maximum(variance / variance.sum(-1, keepdims=True), 1e-20))
                        .reshape(len(values), 16))
    features = np.concatenate(features, axis=1)[:, bundle['selected']]
    normalized = (features - bundle['mean']) / bundle['scale']
    scores = expit((normalized * bundle['coefficient']).sum(-1) + bundle['intercept'])
    return scores / scores.sum(1, keepdims=True)


def main(seed):
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    protocol = {
        'seed': seed, 'subjects': SUBJECTS, 'arms': ARMS,
        'source': 'Ang2012 FBCSP filter-bank/CSP/MI architecture, LDA-based pilot, not exact paper reproduction',
        'paper': 'https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2012.00039/full',
        'data': 'official128Hz author438, Ttrain252/validation36, no extraEA, no E',
        'filters': '9 bands4-8,8-12,...36-40Hz; Butterworth4 offline zero-phase',
        'material_factor': 'only replace band8-12 centre by personal IAF or next-person IAF; keep width4Hz and all other bands',
        'IAF': 'same fitting trials rawT pre-cue1s, full22 meanPSD8-13Hz; refit in each fold for own and donor',
        'CSP': 'existing training-only OVR directions, relative ridge.05,2 each end/class,16 directions/band',
        'selection': 'training-only binary mutual information separately for each OVR,4 extreme-eigenvector pairs,8 dimensions per classifier for all arms',
        'classifier': 'four binary standardized8-dimensional shrinkageLDA models, normalized OVR positive probabilities, no hyperparameter search',
        'validation': 'StratifiedKFold3 shuffle seed42 on252; final fit252 evaluates author36 separately',
        'scope': 'T-only calibration. Current validation historically used. No neural training or E generalization claim.',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write_json(OUT / 'protocol.json', protocol)
    all_data, folds, peaks = {}, {}, {}
    for subject in SUBJECTS:
        values, labels, training, validation = load_training(subject)
        all_data[subject] = values, labels, training, validation
        folds[subject] = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(training, labels[training]))
        peaks[subject] = [alpha_peak(subject, training[fit], labels)[0] for fit, _ in folds[subject]]
        peaks[subject].append(alpha_peak(subject, training, labels)[0])
    write_json(OUT / 'IAF_selection.json', {f'S{s:02d}': p for s, p in peaks.items()})
    records, maximum_error = {}, 0.
    for subject in SUBJECTS:
        values, labels, training, validation = all_data[subject]
        donor = subject % 9 + 1
        output = {'training': training, 'validation': validation, 'labels': labels,
                  'fold_assignment': np.full(len(training), -1, dtype=int)}
        for arm in ARMS:
            out_of_fold = np.zeros((len(training), 4))
            for fold, (fit, held) in enumerate(folds[subject]):
                center = {'fixed_bank': 10., 'personal_alpha': peaks[subject][fold], 'donor_alpha': peaks[donor][fold]}[arm]
                probability, _ = fit_bank(values, labels, training[fit], center, seed)
                out_of_fold[held] = probability[training[held]]
                output['fold_assignment'][held] = fold
            center = {'fixed_bank': 10., 'personal_alpha': peaks[subject][-1], 'donor_alpha': peaks[donor][-1]}[arm]
            probability, bundle = fit_bank(values, labels, training, center, seed)
            path = OUT / f'S{subject:02d}_{arm}_bundle.npz'
            np.savez_compressed(path, **bundle)
            with np.load(path) as saved:
                actual = predict_bundle(values[validation], saved)
            error = float(np.max(np.abs(actual - probability[validation])))
            maximum_error = max(maximum_error, error)
            np.testing.assert_allclose(actual, probability[validation], atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(out_of_fold.sum(1), 1, atol=1e-12)
            output[f'{arm}_oof'] = out_of_fold
            output[f'{arm}_validation'] = probability[validation]
        np.savez_compressed(OUT / f'S{subject:02d}_predictions.npz', **output)
        record = {scope: {arm: float((output[f'{arm}_{scope}'].argmax(1)
                                     == labels[index]).mean()) for arm in ARMS}
                  for scope, index in [('oof', training), ('validation', validation)]}
        records[f'S{subject:02d}'] = record
        print(f'S{subject:02d}', record, flush=True)
    tests = {}
    signs = np.array(list(itertools.product((-1, 1), repeat=9)))
    for control in ('fixed_bank', 'donor_alpha'):
        differences = np.array([r['oof']['personal_alpha'] - r['oof'][control] for r in records.values()])
        null = (signs * differences).mean(1)
        tests[control] = {'delta_pp': float(100 * differences.mean()),
                          'subject_signflip_p': float((np.abs(null) >= abs(differences.mean()) - 1e-12).mean())}
    running = 0.
    for rank, control in enumerate(sorted(tests, key=lambda k: tests[k]['subject_signflip_p'])):
        running = max(running, (2 - rank) * tests[control]['subject_signflip_p'])
        tests[control]['holm2_p'] = min(1., running)
    write_json(OUT / 'fbcsp_calibration.json', {
        'scope': protocol['scope'], 'subjects': records,
        'mean': {scope: {arm: float(np.mean([r[scope][arm] for r in records.values()])) for arm in ARMS}
                 for scope in ('oof', 'validation')},
        'primary_OOF_tests': tests, 'bundle_probability_max_abs_error': maximum_error,
        'classical_fits': 9 * 3 * 4, 'seconds': time.time() - started,
    })
    print('Complete; T only, all9,108 small classical fits', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(42,), required=True)
    main(parser.parse_args().seed)
