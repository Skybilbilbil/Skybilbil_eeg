"""以个人M谱校准同一共享MAtt，保留本人空间基的谱替换对照。"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.linalg import eigh
from scipy.stats import binomtest

from exp_shared_material_adapter import (
    ROOT, DATA, BASE, SUBJECTS, GAINS, OUT as PARENT, load_T, digest,
    shared_model, base_prediction, summary, loss, write_json,
)
from exp_individual_ratio_spectrum import measure, covariance, spectral_score, revised_probability, PAIRS

OUT = ROOT / 'MAtt_baseline/results/shared_spectrum_adapter'
ARMS = ('personal', 'pooled', 'donor', 'flat')


def check_sources():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    for name, expected in protocol['source_sha256'].items():
        assert digest(ROOT / name) == expected, name
    for name, expected in json.loads((OUT / 'input_sha256.json').read_text()).items():
        assert digest(ROOT / name) == expected, name


def calibrate():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'selection.json').exists(), '已有冻结选择，请使用evaluate阶段'
    parent = json.loads((PARENT / 'protocol.json').read_text())
    sources = [Path(__file__), Path(__file__).with_name('exp_shared_material_adapter.py'),
               Path(__file__).with_name('exp_individual_ratio_spectrum.py'),
               Path(__file__).with_name('exp_individual_csp_init.py')]
    protocol = {
        'date': '2026-11-17', 'subjects': SUBJECTS, 'seed': 42, 'arms': ARMS,
        'base_protocol': str((PARENT / 'protocol.json').relative_to(ROOT)),
        'checkpoint': parent['checkpoint'], 'shared_data_and_split': parent['data'] + ';' + parent['split'],
        'material': 'existing class covariance ratio M spectra, reestimated on each persons exact shared T training fold',
        'measurement': 'official raw124:562 points, class arithmetic covariance means; generalized22 eigenvalues and eigenvectors for six class pairs',
        'score': 'Gaussian covariance pairwise likelihood with trial amplitude profiled out; personal training score SD normalization',
        'controls': 'personal eigenvectors fixed throughout; pooled other8 mean log eigenvalues; cyclic next-person eigenvalues; all eigenvalues one',
        'calibration': 'each person/condition minimum TvalCE on0/.25/.5/1/2, numerical ties within1e-7 favor smaller gain; all36 choices frozen before E',
        'secondary_controls': 'also evaluate all spectra at personal-selected gain, changing only eigenvalues',
        'extra_neural_training': 0,
        'interpretation': 'individual spectral structure usable for adaptation only if controls support; Gaussian and scalar-gain design are modeling assumptions',
        'scope': 'single-seed exploratory second pilot after first power-topography E inspection; prior E reused',
        'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in sources},
    }
    write_json(OUT / 'protocol.json', protocol)
    measured = {}
    inputs = [PARENT / 'protocol.json', BASE / 'split.npz', ROOT / parent['checkpoint']]
    diagnostics = {}
    for subject in SUBJECTS:
        values, labels = load_T(subject)
        path = PARENT / f'S{subject:02d}_calibration.npz'
        calibration = np.load(path)
        np.testing.assert_array_equal(labels, calibration['labels'])
        training = calibration['training']
        cov, means, spectrum, basis = measure(values[..., 124:562], labels, training)
        score = spectral_score(cov, basis, spectrum)
        precision = np.linalg.inv(means)
        trace = np.einsum('cij,nji->nc', precision, cov)
        dense = -.5 * (np.linalg.slogdet(means)[1][None] + 22 * np.log(trace / 22))
        dense -= dense.mean(1, keepdims=True)
        np.testing.assert_allclose(score, dense, atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(spectral_score(cov[:8], basis, np.ones_like(spectrum)), 0, atol=0)
        scale = max(float(score[training].std()), 1e-12)
        # 当前训练折的分半谱差异检查，覆盖全谱与去整体幅度后的谱形。
        rng = np.random.default_rng(42 + subject)
        floors = []
        for repeat in range(5):
            groups = [[], []]
            for c in range(4):
                order = rng.permutation(training[labels[training] == c])
                for group, subset in zip(groups, np.array_split(order, 2)):
                    group.append(cov[subset].mean(0))
            half = [np.stack([np.log(eigh(g[b], g[a], eigvals_only=True)) for a, b in PAIRS]) for g in groups]
            shapes = [h - h.mean(1, keepdims=True) for h in half]
            floors.append([float(np.sqrt(np.mean((half[0] - half[1]) ** 2))),
                           float(np.sqrt(np.mean((shapes[0] - shapes[1]) ** 2)))])
        diagnostics[f'S{subject:02d}'] = {'mean_half_floor': np.mean(floors, axis=0).tolist()}
        measured[subject] = {'cov': cov, 'spectrum': spectrum, 'basis': basis, 'scale': scale,
                             'calibration': calibration}
        inputs.extend([path, DATA / f'BCIC_S{subject:02d}_T.mat', DATA / f'BCIC_S{subject:02d}_E.mat'])
    full = np.stack([np.log(measured[s]['spectrum']) for s in SUBJECTS])
    shape = full - full.mean(2, keepdims=True)
    between = [float(np.mean([np.sqrt(np.mean((f[a] - f[b]) ** 2)) for a, b in itertools.combinations(range(9), 2)]))
               for f in (full, shape)]
    floor = np.mean([row['mean_half_floor'] for row in diagnostics.values()], axis=0)
    write_json(OUT / 'measurement.json', {'subjects': diagnostics, 'between': between, 'half_floor': floor.tolist(),
                                         'between_over_floor': (np.array(between) / floor).tolist(),
                                         'order': ['full_log_spectrum', 'centered_log_spectrum_shape']})
    selection = {}
    for subject, record in measured.items():
        calibration = record['calibration']
        validation, labels = calibration['validation'], calibration['labels']
        spectra = {
            'personal': record['spectrum'],
            'pooled': np.exp(np.mean([np.log(measured[s]['spectrum']) for s in SUBJECTS if s != subject], axis=0)),
            'donor': measured[subject % 9 + 1]['spectrum'],
            'flat': np.ones_like(record['spectrum']),
        }
        np.savez(OUT / f'S{subject:02d}_measurement.npz', **spectra, basis=record['basis'],
                 scale=record['scale'], training=calibration['training'], validation=validation, ea=calibration['ea'])
        for arm, spectrum in spectra.items():
            score = spectral_score(record['cov'], record['basis'], spectrum) / record['scale']
            curve = {str(gain): loss(revised_probability(calibration['baseline'][validation], score[validation], gain),
                                     labels[validation]) for gain in GAINS}
            minimum = min(curve.values())
            gain = next(g for g in GAINS if curve[str(g)] <= minimum + 1e-7)
            np.save(OUT / f'S{subject:02d}_{arm}_validation.npy',
                    revised_probability(calibration['baseline'][validation], score[validation], gain))
            selection[f'S{subject:02d}_{arm}'] = {'gain': gain, 'val_loss': curve[str(gain)], 'curve': curve}
        print(f'S{subject:02d}', {a:selection[f'S{subject:02d}_{a}']['gain'] for a in ARMS}, flush=True)
    write_json(OUT / 'selection.json', selection)
    inputs.extend([OUT / 'selection.json', *sorted(OUT.glob('*_measurement.npz'))])
    write_json(OUT / 'input_sha256.json', {str(p.relative_to(ROOT)): digest(p) for p in inputs})


def compare(probabilities, labels):
    result = {'methods': {a: summary(p, labels) for a, p in probabilities.items()}, 'comparisons': {}}
    signs = np.array(list(itertools.product((-1., 1.), repeat=9)))
    actual = probabilities['personal'].argmax(1) == labels
    for control in ('baseline', 'pooled', 'donor', 'flat'):
        reference = probabilities[control].argmax(1) == labels
        difference = (actual.astype(float) - reference.astype(float)).reshape(9, 288).mean(1)
        p = float((np.abs((signs * difference).mean(1)) >= abs(difference.mean()) - 1e-12).mean())
        wins, losses = int((actual & ~reference).sum()), int((reference & ~actual).sum())
        result['comparisons'][control] = {'delta_pp': 100 * float(difference.mean()),
            'subject_delta_pp': (100 * difference).tolist(), 'subject_signflip_p': p,
            'wins': wins, 'losses': losses,
            'exploratory_mcnemar_p': float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.}
    previous = 0.
    for rank, control in enumerate(sorted(result['comparisons'], key=lambda a: result['comparisons'][a]['subject_signflip_p'])):
        previous = max(previous, min(1., (4 - rank) * result['comparisons'][control]['subject_signflip_p']))
        result['comparisons'][control]['subject_Holm4_p'] = previous
    return result


def evaluate():
    check_sources()
    selection = json.loads((OUT / 'selection.json').read_text())
    assert len(selection) == 36
    model = shared_model()
    outputs = {arm: [] for arm in ('baseline', *ARMS)}
    matched_gain = {arm: [] for arm in outputs}
    all_labels, reload_error = [], 0.
    for subject in SUBJECTS:
        source = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat', variable_names=['x_test', 'y_test'])
        values, labels = source['x_test'].astype(np.float64), source['y_test'].reshape(-1).astype(np.int64)
        np.testing.assert_array_equal(np.bincount(labels), [72] * 4)
        measured = np.load(OUT / f'S{subject:02d}_measurement.npz')
        calibration = np.load(PARENT / f'S{subject:02d}_calibration.npz')
        validation = measured['validation']
        training_values, _ = load_T(subject)
        cov_T = covariance(training_values[..., 124:562])
        cov_E = covariance(values[..., 124:562])
        baseline = base_prediction(model, values, measured['ea'])
        outputs['baseline'].append(baseline)
        matched_gain['baseline'].append(baseline)
        personal_gain = selection[f'S{subject:02d}_personal']['gain']
        test = {'baseline': baseline, 'labels': labels}
        for arm in ARMS:
            gain = selection[f'S{subject:02d}_{arm}']['gain']
            score = spectral_score(cov_E, measured['basis'], measured[arm]) / measured['scale']
            probability = revised_probability(baseline, score, gain)
            shared_gain_probability = revised_probability(baseline, score, personal_gain)
            outputs[arm].append(probability)
            matched_gain[arm].append(shared_gain_probability)
            test[arm], test[f'{arm}_matched_gain'] = probability, shared_gain_probability
            replay = revised_probability(calibration['baseline'][validation],
                spectral_score(cov_T[validation], measured['basis'], measured[arm]) / measured['scale'], gain)
            reference = np.load(OUT / f'S{subject:02d}_{arm}_validation.npy')
            error = float(np.abs(replay - reference).max())
            reload_error = max(reload_error, error)
            np.testing.assert_allclose(replay, reference, atol=1e-12, rtol=1e-12)
            assert np.isfinite(probability).all()
            np.testing.assert_allclose(probability.sum(1), 1, atol=1e-6)
        np.savez(OUT / f'S{subject:02d}_predictions.npz', **test)
        all_labels.append(labels)
    labels = np.concatenate(all_labels)
    results = {'protocol': json.loads((OUT / 'protocol.json').read_text()), 'selection': selection,
               'retuned': compare({a:np.concatenate(p) for a,p in outputs.items()}, labels),
               'matched_gain': compare({a:np.concatenate(p) for a,p in matched_gain.items()}, labels)}
    baseline = np.concatenate(outputs['baseline'])
    earlier = np.concatenate([np.load(PARENT / f'S{s:02d}_predictions.npz')['baseline'] for s in SUBJECTS])
    error = float(np.abs(baseline - earlier).max())
    np.testing.assert_allclose(baseline, earlier, atol=2e-6, rtol=2e-6)
    write_json(OUT / 'shared_spectrum_adapter.json', results)
    check_sources()
    write_json(OUT / 'verification.json', {'reloaded36_validation_prediction_max_error': reload_error,
        'baseline_vs_first_pilot_E_max_error': error, 'frozen_inputs_sources_and_selection_unchanged': True,
        'pairwise_spectral_score_equals_dense_profiled_Gaussian': True,
        'flat_spectrum_gives_zero_score': True, 'all9_E_trials_per_class': [72] * 4})
    print(json.dumps(results['retuned'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('calibrate', 'evaluate'), required=True)
    parser.add_argument('--seed', type=int, choices=(42,), required=True)
    args = parser.parse_args()
    {'calibrate': calibrate, 'evaluate': evaluate}[args.stage]()
