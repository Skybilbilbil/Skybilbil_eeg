"""T验证上界诊断后的M校准范围复核，复用三项迁移的既有预测。"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import softmax

import exp_report_guided_transfer as previous
from exp_shared_spectrum_adapter import OUT as SPECTRUM

OUT = previous.ROOT / 'MAtt_baseline/results/report_transfer_gain_check'
GAINS = (0., .25, .5, 1., 2., 4., 8., 16.)
ARMS = ('ordinary', 'material', 'shuffled')


def check():
    previous.check_frozen()
    spec = json.loads((OUT / 'protocol.json').read_text())
    for name, expected in spec['source_sha256'].items():
        assert previous.digest(Path(name)) == expected, name
    for name, expected in json.loads((OUT / 'input_sha256.json').read_text()).items():
        assert previous.digest(Path(name)) == expected, name


def spectrum_scores(material, covariances):
    spectra = np.load(SPECTRUM / f'S{material["subject"]:02d}_measurement.npz')
    return {arm: previous.spectral_score(covariances, material['basis'], spectra[arm]) / material['score_scale']
            for arm in ('personal', 'pooled', 'donor', 'flat')}


def calibrate():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'selection.json').exists(), '已有冻结选择，请继续evaluate'
    previous.check_frozen()
    old = json.loads((previous.OUT / 'selection.json').read_text())
    paths = [Path(__file__), Path(previous.__file__)]
    protocol = {'date': '2026-11-17', 'seed': 42, 'subjects': list(previous.SUBJECTS),
        'reason': 'TvalCE derivative at gain2 is negative forS03/S07/S08', 'gain_grid': GAINS,
        'parameter_transfer': 'reuse all27 saved neural checkpoints and predictions',
        'source_transfer': 'reuse previous T-selected eta and source weights',
        'state_transfer': 'reuse previous T-selected state strength, retune only M gain',
        'joint': 'same15 simplex weights independently selected by TvalCE for ordinary/material/shuffled',
        'material_controls': 'personal/other8mean/cyclicdonor/flat spectra, fixed own spatial basis and same8 gains',
        'scope': 'conditional calibration follow-up after initial exploratory E; inference settings frozen before follow-up E',
        'new_neural_training': 0,
        'source_sha256': {str(p): previous.digest(p) for p in paths}}
    previous.write_json(OUT / 'protocol.json', protocol)
    inputs = [previous.OUT / 'protocol.json', previous.OUT / 'selection.json', previous.OUT / 'gain_boundary_diagnostic.json']
    inputs.extend(previous.OUT.glob('*_material.npz'))
    inputs.extend(previous.OUT.glob('*_validation.npy'))
    inputs.extend(previous.OUT.glob('S??_predictions.npz'))
    inputs.extend(SPECTRUM.glob('*_measurement.npz'))
    selection = {}
    for subject, material in previous.training_items():
        material['subject'] = subject
        values, labels = previous.load_T(subject)
        validation = material['validation']
        scores = spectrum_scores(material, previous.covariance(values[validation, :, 124:562]))
        baseline = material['base_T'][validation]
        neural = {}
        score_for = {}
        for arm, score in scores.items():
            neural['spectrum_' + arm] = baseline
            score_for['spectrum_' + arm] = score
        for arm in previous.PARAMETER_ARMS:
            key = 'parameter_' + arm
            neural[key] = np.load(previous.OUT / f'S{subject:02d}_{arm}_validation.npy')
            score_for[key] = scores['personal']
        for arm in previous.SOURCE_ARMS:
            eta = old['source'][f'S{subject:02d}_{arm}']['selected']['eta']
            key = 'source_' + arm
            neural[key] = baseline
            score_for[key] = previous.source_scores(subject, material,
                previous.covariance(values[validation, :, 124:562]), arm, eta)
        for arm in previous.STATE_ARMS:
            strength = old['state'][f'S{subject:02d}_{arm}']['selected']['strength']
            key = 'state_' + arm
            neural[key] = np.load(previous.OUT / f'S{subject:02d}_state_{arm}_{strength}_validation.npy')
            score_for[key] = scores['personal']
        chosen = {}
        for key, probability in neural.items():
            curve = [{'gain': gain, 'val_loss': previous.loss(
                previous.revised_probability(probability, score_for[key], gain), labels[validation])} for gain in GAINS]
            selected = previous.choose(curve)
            selection[f'S{subject:02d}_{key}'] = {'selected': selected, 'curve': curve}
            chosen[key] = previous.revised_probability(probability, score_for[key], selected['gain'])
            np.save(OUT / f'S{subject:02d}_{key}_validation.npy', chosen[key])
        for arm, parameter, source, state in (
                ('ordinary', 'free', 'uniform', 'ordinary'), ('material', 'material', 'matched', 'material'),
                ('shuffled', 'shuffled', 'shuffled', 'shuffled')):
            components = (chosen['parameter_' + parameter], chosen['source_' + source], chosen['state_' + state])
            curve = [{'weights': weights, 'val_loss': previous.loss(
                sum(w * p for w, p in zip(weights, components)), labels[validation])} for weights in previous.JOINT_WEIGHTS]
            selected = previous.choose(curve)
            selection[f'S{subject:02d}_joint_{arm}'] = {'selected': selected, 'curve': curve}
            np.save(OUT / f'S{subject:02d}_joint_{arm}_validation.npy', sum(w * p for w, p in zip(selected['weights'], components)))
    previous.write_json(OUT / 'selection.json', selection)
    inputs.extend([OUT / 'selection.json', *OUT.glob('*_validation.npy')])
    previous.write_json(OUT / 'input_sha256.json', {str(p): previous.digest(p) for p in inputs})
    print('all9 gain and joint selections frozen', len(selection), flush=True)


def evaluate():
    check()
    selections = json.loads((OUT / 'selection.json').read_text())
    old = json.loads((previous.OUT / 'selection.json').read_text())
    families = {'spectrum': {}, 'parameter': {}, 'source': {}, 'state': {}, 'joint': {}}
    labels_all, replay_error = [], 0.
    for subject, material in previous.training_items():
        material['subject'] = subject
        data = np.load(previous.OUT / f'S{subject:02d}_predictions.npz')
        labels_all.append(data['labels'])
        # 此处只重用原E试次与已存预测，模型权重和适配算子均来自先前T选择。
        values = loadmat(previous.DATA / f'BCIC_S{subject:02d}_E.mat', variable_names=['x_test'])['x_test']
        covariances = previous.covariance(values[..., 124:562])
        scores = spectrum_scores(material, covariances)
        baseline = data['parameter_shared']
        current = {family: {'shared': baseline} for family in families}
        for arm, score in scores.items():
            gain = selections[f'S{subject:02d}_spectrum_{arm}']['selected']['gain']
            current['spectrum'][arm] = previous.revised_probability(baseline, score, gain)
        for arm in previous.PARAMETER_ARMS:
            gain = selections[f'S{subject:02d}_parameter_{arm}']['selected']['gain']
            current['parameter'][arm] = previous.revised_probability(data['parameter_' + arm], scores['personal'], gain)
        for arm in previous.SOURCE_ARMS:
            eta = old['source'][f'S{subject:02d}_{arm}']['selected']['eta']
            score = previous.source_scores(subject, material, covariances, arm, eta)
            gain = selections[f'S{subject:02d}_source_{arm}']['selected']['gain']
            current['source'][arm] = previous.revised_probability(baseline, score, gain)
        for arm in previous.STATE_ARMS:
            old_gain = old['state'][f'S{subject:02d}_{arm}']['selected']['gain']
            old_probability = data['state_' + arm + '_spectrum']
            assert old_probability.min() > 0
            restored = old_probability.copy() if old_gain == 0 else softmax(
                np.log(old_probability.astype(np.float64)) - old_gain * scores['personal'], axis=1)
            replay = previous.revised_probability(restored, scores['personal'], old_gain)
            replay_error = max(replay_error, float(np.abs(replay - old_probability).max()))
            np.testing.assert_allclose(replay, old_probability, atol=1e-12, rtol=1e-8)
            gain = selections[f'S{subject:02d}_state_{arm}']['selected']['gain']
            current['state'][arm] = previous.revised_probability(restored, scores['personal'], gain)
        for family in ('parameter', 'source', 'state', 'joint'):
            current[family]['personal_spectrum'] = current['spectrum']['personal']
        for arm, parameter, source, state in (
                ('ordinary', 'free', 'uniform', 'ordinary'), ('material', 'material', 'matched', 'material'),
                ('shuffled', 'shuffled', 'shuffled', 'shuffled')):
            weights = selections[f'S{subject:02d}_joint_{arm}']['selected']['weights']
            components = (current['parameter'][parameter], current['source'][source], current['state'][state])
            current['joint'][arm] = sum(w * p for w, p in zip(weights, components))
        payload = {'labels': data['labels']}
        for family, methods in current.items():
            for name, probability in methods.items():
                assert np.isfinite(probability).all()
                np.testing.assert_allclose(probability.sum(1), 1., atol=2e-6)
                families[family].setdefault(name, []).append(probability)
                payload[family + '_' + name] = probability
        np.savez(OUT / f'S{subject:02d}_predictions.npz', **payload)
    comparisons = {
        'spectrum': [('personal', control) for control in ('shared', 'pooled', 'donor', 'flat')],
        'parameter': [('material', control) for control in ('shared', 'personal_spectrum', 'free', 'shuffled')],
        'source': [('matched', control) for control in ('shared', 'personal_spectrum', 'uniform', 'shuffled')],
        'state': [('material', control) for control in ('shared', 'personal_spectrum', 'ordinary', 'shuffled', 'pooled')],
        'joint': [('material', control) for control in ('shared', 'personal_spectrum', 'ordinary', 'shuffled')],
    }
    results = {'protocol': json.loads((OUT / 'protocol.json').read_text())}
    labels = np.concatenate(labels_all)
    for family, outputs in families.items():
        results[family] = previous.paired_summary({k: np.concatenate(v) for k, v in outputs.items()}, labels, comparisons[family])
    all_comparisons = [row for family in families for row in results[family]['comparisons'].values()]
    adjusted = 0.
    for rank, row in enumerate(sorted(all_comparisons, key=lambda r: r['signflip_p'])):
        adjusted = max(adjusted, min(1., (len(all_comparisons) - rank) * row['signflip_p']))
        row['global_Holm21_p'] = adjusted
    previous.write_json(OUT / 'report_transfer_gain_check.json', results)
    previous.write_json(OUT / 'verification.json', {'state_probability_roundtrip_error': replay_error,
        'sources_inputs_and_choices_hashed': True, 'new_neural_training': 0})
    check()
    for family in families:
        print(family, {name: round(row['accuracy'] * 100, 3) for name, row in results[family]['methods'].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('calibrate', 'evaluate'), required=True)
    parser.add_argument('--seed', choices=(42,), type=int, default=42)
    arguments = parser.parse_args()
    globals()[arguments.stage]()


if __name__ == '__main__':
    main()
