"""共享MAtt的个人功率拓扑适配，九人、seed42的低成本验证。

个人IAF与类别功率均值直接进入校正分数，固定10Hz、空间置换及他人
模板作为对照。沿用共享模型训练/验证索引，先冻结全部选择再评价E。
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import welch
from scipy.special import softmax
from scipy.stats import binomtest

# 先加载当前共享模型，避免历史逐人脚本改变mAtt包的来源。
from exp_optimizer_projection import ROOT, WIN, STEP, ARGS, build_matt_model, probabilities
from alignment import compute_ea_matrix_from_numpy, apply_ea_to_numpy
from exp_report_mu_prior import alpha_peak, RAW
from analyze_personal_tf_calibration import band_power
from exp_individual_csp_init import write_json

OUT = ROOT / 'MAtt_baseline/results/shared_material_adapter'
BASE = ROOT / 'MAtt_baseline/results/optimizer_projection'
DATA = ROOT / 'saved_data/matt_official_data/data/BCICIV_2a_mat'
SUBJECTS = tuple(range(1, 10))
ARMS = ('own', 'fixed10', 'spatial_shuffle', 'donor')
GAINS = (0., .25, .5, 1., 2.)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_T(subject):
    data = loadmat(DATA / f'BCIC_S{subject:02d}_T.mat', variable_names=['x_train', 'y_train'])
    return data['x_train'].astype(np.float64), data['y_train'].reshape(-1).astype(np.int64)


def power_features(values, peak):
    # 连续带边界避免把不同IAF合并到相同的1Hz离散频带。
    frequency, spectrum = welch(values[..., 124:562], fs=128, nperseg=128,
                                 noverlap=64, nfft=512, axis=-1)
    power = band_power(spectrum, frequency, [peak])[:, 0]
    return 10 * np.log10(np.maximum(power, 1e-20))


def profile(features, labels, training):
    mean = features[training].mean(0)
    scale = features[training].std(0) + 1e-6
    # 报告的类条件功率拓扑以dB表示，类均值在功率域计算。
    power = 10 ** (features[training] / 10)
    centers = np.stack([10 * np.log10(power[labels[training] == c].mean(0)) for c in range(4)])
    template = (centers - mean) / scale
    return mean, scale, template


def material_scores(features, payload):
    standardized = (features - payload['mean']) / payload['scale']
    template = payload['template']
    # -||z-t_c||²/2中与类别无关的-||z||²/2在softmax中抵消。
    scores = standardized @ template.T - .5 * (template ** 2).sum(1)
    return scores - scores.mean(1, keepdims=True)


def adjust(base_probability, features, payload, gain):
    scores = material_scores(features, payload) / payload['score_scale']
    return softmax(np.log(np.maximum(base_probability, 1e-15)) + gain * scores, axis=1)


def loss(probability, labels):
    return float(-np.log(np.maximum(probability[np.arange(len(labels)), labels], 1e-15)).mean())


def shared_model():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    model = build_matt_model(WIN, STEP, ARGS).cuda().eval()
    model.load_state_dict(torch.load(ROOT / protocol['checkpoint'], weights_only=True))
    assert str(Path(__import__('mAtt').__file__).resolve()).startswith(str(ROOT / 'MAtt_baseline'))
    return model


def base_prediction(model, values, ea):
    aligned = apply_ea_to_numpy(values, ea).astype(np.float32)
    return probabilities(model, torch.tensor(aligned, device='cuda'))


def check_sources():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    for name, expected in protocol['source_sha256'].items():
        assert digest(ROOT / name) == expected, name
    for name, expected in json.loads((OUT / 'input_sha256.json').read_text()).items():
        assert digest(ROOT / name) == expected, name


def prepare():
    if not torch.cuda.is_available():
        raise RuntimeError('共享模型预测需要CUDA')
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'selection.json').exists(), '已有选择记录，请核对后使用后续阶段'
    training_record = json.loads((BASE / 'optimizer_projection.json').read_text())['training']
    arm = min(training_record, key=lambda name: training_record[name]['42']['val_loss'])
    checkpoint = BASE / f'{arm}_s42.pt'
    split = np.load(BASE / 'split.npz')
    np.testing.assert_array_equal(np.sort(np.r_[split['train_index'], split['val_index']]), np.arange(2592))
    assert not np.intersect1d(split['train_index'], split['val_index']).size
    dependencies = [Path(__file__), Path(__file__).with_name('exp_optimizer_projection.py'),
                    Path(__file__).with_name('exp_mixopt_d12.py'),
                    Path(__file__).with_name('exp_report_mu_prior.py'),
                    Path(__file__).with_name('analyze_personal_tf_calibration.py'),
                    ROOT / 'preprocess/alignment.py', *sorted((ROOT / 'MAtt_baseline/mAtt').glob('*.py'))]
    protocol = {
        'date': '2026-11-17', 'subjects': SUBJECTS, 'seed': 42, 'arms': ARMS,
        'checkpoint': str(checkpoint.relative_to(ROOT)),
        'base_selection': 'minimum stored T validation CE among two optimizer arms at fixed seed42',
        'base_args': ARGS, 'base_window': WIN, 'base_step': STEP,
        'data': 'official128Hz full562; original per-person transductive EA from unlabeled T+E',
        'split': 'exact existing shared2203train/389validation indices, E288 per person',
        'measurement': 'T-train-only pre-cue IAF8-13Hz; official raw-channel IAF+-1.5Hz class mean power topography',
        'power': 'author438 subset124:562;1s Welch Hann50% overlap,nfft512;continuous band integration',
        'adapter': 'fixed standardized class power prototypes, squared-distance score, log-probability residual',
        'controls': 'fixed10 recomputes own templates; spatial_shuffle permutes own22 template coordinates; donor transfers next-person IAF and standardized templates',
        'donor_normalization': 'recipient train-only mean/SD at donor IAF; transferred donor templates; recipient training score normalization',
        'trainable_network_parameters': 0, 'gain_grid': GAINS,
        'selection': 'per-person per-arm minimum ordinary TvalCE including gain0; freeze all36 choices before E labels',
        'inference': 'one raw official trial; saved person-specific EA, peak, normalization, prototypes and gain; no class labels or new rest segment',
        'attribution_scope': 'joint report-defined frequency/power-topography calibration, reestimated on current training fold; historical ERD correlation and neural mechanism separately interpreted',
        'primary_tests': 'own vs base/fixed10/spatial_shuffle/donor, exact paired nine-subject signflip; Holm4',
        'scope': 'single-seed exploratory pilot, E historically inspected; extra nativeT rest used solely for IAF measurement',
        'source_sha256': {str(path.relative_to(ROOT)): digest(path) for path in dependencies},
    }
    write_json(OUT / 'protocol.json', protocol)
    inputs = [checkpoint, BASE / 'split.npz', BASE / f'{arm}_s42_val.npy']
    expected_val = np.load(BASE / f'{arm}_s42_val.npy')
    model = shared_model()
    profiles, baseline_checks = {}, {}
    for subject in SUBJECTS:
        values, labels = load_T(subject)
        training = split['train_index'][split['train_index'] // 288 == subject - 1] % 288
        validation = split['val_index'][split['val_index'] // 288 == subject - 1] % 288
        assert all((labels[training] == c).sum() >= 60 for c in range(4))
        peak, boundary = alpha_peak(subject, training, labels)
        native_file = RAW / f'A{subject:02d}T.mat'
        # E仅参与已有无标签EA统计，当前阶段未请求y_test字段。
        e_values = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat', variable_names=['x_test'])['x_test']
        ea = compute_ea_matrix_from_numpy(np.concatenate((values, e_values), axis=0))
        probability = base_prediction(model, values, ea)
        ordered = (split['val_index'] // 288 == subject - 1)
        error = float(np.abs(probability[validation] - expected_val[ordered]).max())
        np.testing.assert_allclose(probability[validation], expected_val[ordered], atol=2e-6, rtol=2e-6)
        np.savez(OUT / f'S{subject:02d}_calibration.npz', training=training, validation=validation,
                 labels=labels, ea=ea, baseline=probability, peak=peak)
        profiles[subject] = {}
        for name, frequency in (('own', peak), ('fixed10', 10.)):
            mean, scale, template = profile(power_features(values, frequency), labels, training)
            profiles[subject][name] = {'mean': mean, 'scale': scale, 'template': template, 'peak': frequency}
        baseline_checks[f'S{subject:02d}'] = {'training_n': len(training), 'validation_n': len(validation),
                                           'IAF_hz': peak, 'boundary_peak': boundary, 'prediction_error': error}
        inputs.extend([DATA / f'BCIC_S{subject:02d}_{part}.mat' for part in ('T', 'E')])
        # 原始静息文件位于仓库外，绝对路径保留其来源。
        baseline_checks[f'S{subject:02d}']['native_T_sha256'] = digest(native_file)
        print(f'S{subject:02d} baseline checked, IAF={peak:.4f}, train={len(training)}, val={len(validation)}', flush=True)
    for subject in SUBJECTS:
        values, labels = load_T(subject)
        calibration = np.load(OUT / f'S{subject:02d}_calibration.npz')
        donor = subject % 9 + 1
        own = profiles[subject]['own']
        shuffled = dict(own)
        permutation = np.random.default_rng(10000 + subject).permutation(22)
        shuffled['template'] = own['template'][:, permutation]
        np.testing.assert_array_equal(np.sort(shuffled['template'], axis=1), np.sort(own['template'], axis=1))
        donor_features = power_features(values, profiles[donor]['own']['peak'])
        mean = donor_features[calibration['training']].mean(0)
        scale = donor_features[calibration['training']].std(0) + 1e-6
        transferred = dict(profiles[donor]['own'], mean=mean, scale=scale)
        candidates = {'own': own, 'fixed10': profiles[subject]['fixed10'],
                      'spatial_shuffle': shuffled, 'donor': transferred}
        for name, payload in candidates.items():
            features = power_features(values, payload['peak'])
            scores = material_scores(features, payload)
            payload = dict(payload, score_scale=float(scores[calibration['training']].std()) + 1e-6)
            assert payload['template'].shape == (4, 22) and np.isfinite(scores).all()
            np.savez(OUT / f'S{subject:02d}_{name}_profile.npz', **payload)
    write_json(OUT / 'input_sha256.json', {str(path.relative_to(ROOT)): digest(path) for path in inputs})
    write_json(OUT / 'self_checks.json', {'subjects': baseline_checks, 'exact_shared_split_reused': True,
                                        'spatial_shuffle_same_row_value_multiset': True})


def select():
    check_sources()
    selection = {}
    for subject in SUBJECTS:
        values, labels = load_T(subject)
        calibration = np.load(OUT / f'S{subject:02d}_calibration.npz')
        validation = calibration['validation']
        for arm in ARMS:
            path = OUT / f'S{subject:02d}_{arm}_profile.npz'
            payload = dict(np.load(path))
            features = power_features(values, float(payload['peak']))
            curve = {str(gain): loss(adjust(calibration['baseline'][validation], features[validation], payload, gain),
                                     labels[validation]) for gain in GAINS}
            gain = float(min(curve, key=curve.get))
            payload.update(gain=gain, ea=calibration['ea'])
            np.savez(OUT / f'S{subject:02d}_{arm}_adapter.npz', **payload)
            prediction = adjust(calibration['baseline'][validation], features[validation], payload, gain)
            np.save(OUT / f'S{subject:02d}_{arm}_validation.npy', prediction)
            selection[f'S{subject:02d}_{arm}'] = {'gain': gain, 'val_loss': curve[str(gain)], 'curve': curve}
    write_json(OUT / 'selection.json', selection)
    frozen = sorted(OUT.glob('*_adapter.npz')) + sorted(OUT.glob('*_validation.npy')) + [OUT / 'selection.json']
    write_json(OUT / 'selection_sha256.json', {str(p.relative_to(ROOT)): digest(p) for p in frozen})
    print('All36 personal adaptation choices frozen before E evaluation', flush=True)


def summary(probability, labels):
    correct = (probability.argmax(1) == labels).reshape(9, 288)
    low = np.array([s in (2, 4, 5, 6) for s in SUBJECTS])
    return {'accuracy': float(correct.mean()), 'low4': float(correct[low].mean()),
            'high5': float(correct[~low].mean()),
            'per_subject': {f'S{s:02d}': float(row.mean()) for s, row in zip(SUBJECTS, correct)}}


def evaluate():
    check_sources()
    frozen = json.loads((OUT / 'selection_sha256.json').read_text())
    for name, expected in frozen.items():
        assert digest(ROOT / name) == expected, name
    selection = json.loads((OUT / 'selection.json').read_text())
    assert len(selection) == 36
    model = shared_model()
    predictions = {arm: [] for arm in ('baseline', *ARMS)}
    all_labels = []
    reload_error = 0.
    for subject in SUBJECTS:
        source = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat', variable_names=['x_test', 'y_test'])
        values, labels = source['x_test'].astype(np.float64), source['y_test'].reshape(-1).astype(np.int64)
        np.testing.assert_array_equal(np.bincount(labels), [72] * 4)
        calibration = np.load(OUT / f'S{subject:02d}_calibration.npz')
        base = base_prediction(model, values, calibration['ea'])
        predictions['baseline'].append(base)
        test = {'baseline': base, 'labels': labels}
        training_values, _ = load_T(subject)
        validation = calibration['validation']
        for arm in ARMS:
            payload = dict(np.load(OUT / f'S{subject:02d}_{arm}_adapter.npz'))
            features = power_features(values, float(payload['peak']))
            probability = adjust(base, features, payload, float(payload['gain']))
            predictions[arm].append(probability)
            test[arm] = probability
            replay = adjust(calibration['baseline'][validation],
                            power_features(training_values[validation], float(payload['peak'])), payload,
                            float(payload['gain']))
            stored = np.load(OUT / f'S{subject:02d}_{arm}_validation.npy')
            reload_error = max(reload_error, float(np.abs(replay - stored).max()))
            np.testing.assert_allclose(replay, stored, atol=0, rtol=0)
            assert np.isfinite(probability).all()
            np.testing.assert_allclose(probability.sum(1), 1., atol=1e-12)
        np.savez(OUT / f'S{subject:02d}_predictions.npz', **test)
        all_labels.append(labels)
    labels = np.concatenate(all_labels)
    predictions = {arm: np.concatenate(value) for arm, value in predictions.items()}
    protocol = json.loads((OUT / 'protocol.json').read_text())
    base_arm = Path(protocol['checkpoint']).stem.rsplit('_s', 1)[0]
    historical = np.load(BASE / f'{base_arm}_predictions.npz')['single'][0]
    baseline_error = float(np.abs(predictions['baseline'] - historical).max())
    np.testing.assert_allclose(predictions['baseline'], historical, atol=2e-6, rtol=2e-6)
    results = {'protocol': protocol, 'methods': {a: summary(p, labels) for a, p in predictions.items()},
               'comparisons': {}, 'selection': selection}
    signs = np.array(list(itertools.product((-1., 1.), repeat=9)))
    for control in ('baseline', 'fixed10', 'spatial_shuffle', 'donor'):
        actual, reference = predictions['own'].argmax(1) == labels, predictions[control].argmax(1) == labels
        difference = (actual.astype(float) - reference.astype(float)).reshape(9, 288).mean(1)
        observed = abs(difference.mean())
        p = float((np.abs((signs * difference).mean(1)) >= observed - 1e-12).mean())
        wins, losses = int((actual & ~reference).sum()), int((reference & ~actual).sum())
        results['comparisons'][control] = {'delta_pp': 100 * float(difference.mean()),
            'subject_delta_pp': (100 * difference).tolist(), 'improved_subjects': int((difference > 0).sum()),
            'worsened_subjects': int((difference < 0).sum()), 'exact_subject_signflip_p': p,
            'wins': wins, 'losses': losses,
            'exploratory_mcnemar_p': float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.}
    ordered = sorted(results['comparisons'], key=lambda c: results['comparisons'][c]['exact_subject_signflip_p'])
    previous = 0.
    for index, control in enumerate(ordered):
        previous = max(previous, min(1., (4 - index) * results['comparisons'][control]['exact_subject_signflip_p']))
        results['comparisons'][control]['subject_Holm4_p'] = previous
    write_json(OUT / 'shared_material_adapter.json', results)
    write_json(OUT / 'verification.json', {'reloaded36_validation_prediction_max_error': reload_error,
        'baseline_E_prediction_max_error': baseline_error, 'baseline_inputs_and_source_hashes_unchanged': True,
        'frozen_selection_files_unchanged': True, 'all9_E_trials_per_class': [72] * 4,
        'all_probabilities_finite_and_normalized': True})
    print(json.dumps({'methods': results['methods'], 'comparisons': results['comparisons']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('prepare', 'select', 'evaluate'), required=True)
    parser.add_argument('--seed', type=int, choices=(42,), required=True)
    args = parser.parse_args()
    {'prepare': prepare, 'select': select, 'evaluate': evaluate}[args.stage]()
