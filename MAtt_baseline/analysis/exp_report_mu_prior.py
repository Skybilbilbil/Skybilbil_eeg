"""九人直接报告特征验证：训练折个人 alpha 峰与 mu 功率拓扑修正原版 MAtt。

prepare 只读 T。E 评估在个人增益选择全部落盘后进行。
原始 T 的提示前一秒用于估计峰频，分类输入仍为官方438点。
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import welch
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from exp_individual_csp_init import (
    ROOT, DATA, OUT as BASELINES, SUBJECTS, SEEDS, load_training,
    make_model, probabilities, paired, use_batched, write_json,
)

OUT = ROOT / 'MAtt_baseline' / 'results' / 'report_mu_prior'
RAW = Path.home() / 'mne_data' / 'MNE-bnci-data' / '~bci' / 'database' / '001-2014'
CONDITIONS = ('matched', 'fixed10', 'channel_permuted', 'donor')
SCOPES = ('four_class', 'hand_pair')
GAINS = (0.0, 0.25, 0.5, 1.0, 2.0)
LOW = {2, 4, 5, 6}


def alpha_peak(subject, training, official_labels):
    """从同一T训练252试次的提示前1秒估计8–13Hz峰，边界峰不外插。"""
    segments, labels = [], []
    runs = np.atleast_1d(loadmat(RAW / f'A{subject:02d}T.mat', squeeze_me=True,
                               struct_as_record=False)['data'])
    for run in runs:
        targets = np.asarray(run.y).reshape(-1)
        if not len(targets):
            continue
        sampling_rate = int(run.fs)
        for trial, label in zip(np.asarray(run.trial).reshape(-1), targets):
            # BNCI trial 是试次开始，视觉类别提示在其后2秒。
            cue = int(trial) - 1 + 2 * sampling_rate
            segments.append(run.X[cue - sampling_rate:cue, :22].T)
            labels.append(int(label) - 1)
    np.testing.assert_array_equal(labels, official_labels)
    rest = np.stack(segments)[training]
    frequency, power = welch(rest, fs=250, nperseg=250, noverlap=0, nfft=2048, axis=-1)
    spectrum = power.mean((0, 1))
    candidates = np.flatnonzero((frequency >= 8) & (frequency <= 13))
    index = candidates[np.argmax(spectrum[candidates])]
    boundary = index in (candidates[0], candidates[-1])
    peak = float(frequency[index])
    if not boundary:
        left, center, right = np.log(spectrum[index - 1:index + 2])
        shift = 0.5 * (left - right) / (left - 2 * center + right)
        peak += float(np.clip(shift, -0.5, 0.5) * (frequency[1] - frequency[0]))
    assert 8 <= peak <= 13
    return peak, bool(boundary)


def mu_features(values, peak):
    """与报告相同的Welch带积分思路，输出22维log mu功率。"""
    frequency, spectrum = welch(values.astype(np.float64), fs=128, nperseg=128,
                                noverlap=64, axis=-1)
    mask = (frequency >= peak - 1.5) & (frequency <= peak + 1.5)
    assert mask.sum() >= 2
    power = np.trapezoid(spectrum[..., mask], frequency[mask], axis=-1)
    return np.log(np.maximum(power, 1e-20))


def fit_profile(values, labels, training, peak):
    features = mu_features(values, peak)
    mean, scale = features[training].mean(0), features[training].std(0) + 1e-6
    standardized = (features - mean) / scale
    profile = {'peak': peak, 'mean': mean, 'scale': scale}
    for scope in SCOPES:
        index = training if scope == 'four_class' else training[labels[training] < 2]
        classifier = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(
            standardized[index], labels[index])
        profile[scope] = {'coefficient': classifier.coef_, 'intercept': classifier.intercept_}
    # 报告左右手空间差分的当前训练折版本，含功率均值比与log功率均值差。
    power = np.exp(features)
    profile['hand_log_mean_power_ratio'] = np.log(power[training[labels[training] == 0]].mean(0)
                                                  / power[training[labels[training] == 1]].mean(0))
    profile['hand_mean_log_power_difference'] = (features[training[labels[training] == 0]].mean(0)
                                                 - features[training[labels[training] == 1]].mean(0))
    return profile


def adjusted_probability(neural, score, gain, scope):
    log_probability = np.log(np.maximum(neural.astype(np.float64), 1e-15))
    if scope == 'four_class':
        # p'(c|x) ∝ p_MAtt(c|x) exp(alpha * s_mu,c(x))。
        return softmax(log_probability + gain * score, axis=1)
    # 报告证据最强的左右手子问题，所有试次均应用同一无标签前向公式。
    hand_logits = log_probability[:, :2].copy()
    hand_logits[:, 1] += gain * score[:, 0]
    revised = neural.astype(np.float64).copy()
    revised[:, :2] = neural[:, :2].sum(1, keepdims=True) * softmax(hand_logits, axis=1)
    return revised / revised.sum(1, keepdims=True)


class ReportMuPrior(torch.nn.Module):
    """完整推理模型，forward输入N×1×22×438，返回四类log概率。"""

    def __init__(self, payload):
        super().__init__()
        self.matt = make_model(payload['seed'])
        self.matt.load_state_dict(payload['matt'])
        self.peak = payload['peak']
        self.gain = payload['gain']
        self.scope = payload['scope']
        for name in ('mean', 'scale', 'coefficient', 'intercept', 'score_scale'):
            self.register_buffer(name, payload[name].double().cpu())

    def mu_score(self, values):
        features = mu_features(values[:, 0].detach().cpu().numpy(), self.peak)
        standardized = (features - self.mean.cpu().numpy()) / self.scale.cpu().numpy()
        score = standardized @ self.coefficient.cpu().numpy().T + self.intercept.cpu().numpy()
        if self.scope == 'four_class':
            score -= score.mean(1, keepdims=True)
        return score / float(self.score_scale)

    def forward(self, values):
        neural = self.matt(values).softmax(1).detach().cpu().numpy()
        revised = adjusted_probability(neural, self.mu_score(values), self.gain, self.scope)
        return torch.tensor(np.log(np.maximum(revised, 1e-15)), device=values.device)


def prepare():
    protocol = {
        'subjects': SUBJECTS, 'seeds': SEEDS, 'conditions': CONDITIONS, 'scopes': SCOPES, 'gains': GAINS,
        'base': 'existing original author MAtt, official128Hz438point, train252/validation36, same saved weights',
        'measurement': '22-channel log Welch power at personal alpha_peak +/-1.5Hz; class-conditional shrinkage LDA',
        'alpha_estimation': 'same252 T trials, native250Hz cue-preceding1s, all22 channels, peak8-13Hz, nfft2048',
        'additional_training_context': 'IAF uses raw pre-cue data from the same T-training trials; inference uses official438point only',
        'profile_controls': '10Hz refit, fixed permutation of own coefficient columns, cyclic next-subject profile',
        'gain_selection': 'minimum whole-four-class T-validation NLL, ties prefer smaller gain',
        'hand_pair': 'adjust right-vs-left conditional odds, preserve original total hand probability',
        'four_class': 'geometric probability correction with four mu topography scores',
        'scope': 'exploratory, all E historically inspected; evaluated after all T choices are saved',
        'raw_profile_preprocessing': 'IAF from native pre-cue data without ICA; historical published IAF not loaded',
        'donor': 'subject+1 modulo9, donor weights in recipient train-standardized mu feature coordinates',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write_json(OUT / 'protocol.json', protocol)
    training_data, profiles, metadata = {}, {}, {}
    for subject in SUBJECTS:
        values, labels, training, validation = load_training(subject)
        peak, boundary = alpha_peak(subject, training, labels)
        training_data[subject] = (values, labels, training, validation)
        profiles[(subject, 'personal')] = fit_profile(values, labels, training, peak)
        profiles[(subject, 'fixed10')] = fit_profile(values, labels, training, 10.0)
        metadata[f'S{subject:02d}'] = {'alpha_peak_hz': peak, 'peak_at_boundary': boundary,
                                      'native_official_T_trial_order_identical': True,
                                      'training_indices': training.tolist(), 'validation_indices': validation.tolist()}
        print(f'S{subject:02d}', 'alpha_peak', round(peak, 3), 'boundary', boundary, flush=True)
    write_json(OUT / 'measurement.json', metadata)
    selection = {'runs': {}, 'inference_max_error': 0.0}
    for subject in SUBJECTS:
        values, labels, training, validation = training_data[subject]
        personal = profiles[(subject, 'personal')]
        np.savez(OUT / f'S{subject:02d}_measured_topology.npz',
                 hand_log_mean_power_ratio=personal['hand_log_mean_power_ratio'],
                 hand_mean_log_power_difference=personal['hand_mean_log_power_difference'])
        for condition in CONDITIONS:
            source_subject = subject % 9 + 1 if condition == 'donor' else subject
            source_kind = 'fixed10' if condition == 'fixed10' else 'personal'
            profile = profiles[(source_subject, source_kind)]
            features = mu_features(values, profile['peak'])
            mean, scale = features[training].mean(0), features[training].std(0) + 1e-6
            standardized = (features - mean) / scale
            for scope in SCOPES:
                coefficient = profile[scope]['coefficient'].copy()
                intercept = profile[scope]['intercept'].copy()
                if condition == 'channel_permuted':
                    order = np.random.default_rng(30000 + subject).permutation(22)
                    coefficient = coefficient[:, order]
                score = standardized @ coefficient.T + intercept
                if scope == 'four_class':
                    score -= score.mean(1, keepdims=True)
                score_scale = max(float(score[training].std()), 1e-6)
                score /= score_scale
                for seed in SEEDS:
                    tag = f'S{subject:02d}_{scope}_{condition}_s{seed}'
                    base_tag = f'S{subject:02d}_original_s{seed}'
                    neural = np.load(BASELINES / f'{base_tag}_validation.npy')
                    curve = []
                    for gain in GAINS:
                        probability = adjusted_probability(neural, score[validation], gain, scope)
                        loss = float(-np.log(probability[np.arange(len(validation)), labels[validation]]).mean())
                        curve.append((gain, loss))
                    gain, loss = min(curve, key=lambda item: item[1])
                    arrays = {'mean': mean, 'scale': scale, 'coefficient': coefficient,
                              'intercept': intercept, 'score_scale': np.asarray(score_scale)}
                    payload = {key: torch.tensor(value) for key, value in arrays.items()}
                    payload.update({'subject': subject, 'seed': seed, 'scope': scope, 'condition': condition,
                                    'profile_subject': source_subject, 'peak': profile['peak'], 'gain': gain,
                                    'matt': torch.load(BASELINES / f'{base_tag}.pt', weights_only=True)})
                    path = OUT / f'{tag}_bundle.pt'
                    torch.save(payload, path)
                    model = ReportMuPrior(torch.load(path, weights_only=True)).eval()
                    actual = probabilities(model, torch.tensor(values[validation, None], device='cuda'))
                    expected = adjusted_probability(neural, score[validation], gain, scope)
                    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-4)
                    selection['inference_max_error'] = max(selection['inference_max_error'], float(np.abs(actual - expected).max()))
                    mask = labels[validation] < 2
                    hand_accuracy = None
                    if scope == 'hand_pair':
                        hand_prediction = (score[validation][mask, 0] > 0).astype(np.int64)
                        hand_accuracy = float((hand_prediction == labels[validation][mask]).mean())
                    selection['runs'][tag] = {'gain': gain, 'val_loss': loss, 'curve': curve,
                                             'val_acc': float((expected.argmax(1) == labels[validation]).mean()),
                                             'mu_hand_only_val_accuracy': hand_accuracy}
        print(f'S{subject:02d}', 'validation choices saved in memory', flush=True)
    write_json(OUT / 'selection.json', selection)


def scores(probability, labels, subjects):
    correct = probability.argmax(1) == labels
    return {'accuracy': float(correct.mean()), 'low4': float(correct[np.isin(subjects, sorted(LOW))].mean()),
            'high5': float(correct[~np.isin(subjects, sorted(LOW))].mean()),
            'per_subject': {f'S{subject:02d}': float(correct[subjects == subject].mean()) for subject in SUBJECTS}}


def evaluate():
    selection = json.loads((OUT / 'selection.json').read_text(encoding='utf-8'))
    base_selection = json.loads((BASELINES / 'selection.json').read_text(encoding='utf-8'))
    selected_seeds = {subject: int(base_selection[f'S{subject:02d}_original'].split('_s')[-1])
                      for subject in SUBJECTS}
    assert len(selection['runs']) == 216
    result = {'selection': selection, 'same_seed': {}, 'validation_selected': {}, 'best_per_subject': {}}
    predictions = {f'{scope}_{condition}': {seed: [] for seed in SEEDS} for scope in SCOPES for condition in CONDITIONS}
    predictions['original'] = {seed: [] for seed in SEEDS}
    selected = {method: [] for method in predictions}
    all_labels = []
    best = {method: {} for method in predictions}
    mu_hand = {condition: {'correct': 0, 'trials': 0} for condition in CONDITIONS}
    for subject in SUBJECTS:
        source = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat')
        values = torch.tensor(source['x_test'][:, None, :, 124:562].astype(np.float32), device='cuda')
        labels = source['y_test'].reshape(-1).astype(np.int64)
        all_labels.append(labels)
        chosen = selected_seeds[subject]
        per_method = {method: [] for method in predictions}
        for seed in SEEDS:
            neural = np.load(BASELINES / f'S{subject:02d}_original_s{seed}_test.npz')['probability']
            predictions['original'][seed].append(neural)
            per_method['original'].append(float((neural.argmax(1) == labels).mean()))
            if seed == chosen:
                selected['original'].append(neural)
            current = {'original': neural}
            for scope in SCOPES:
                for condition in CONDITIONS:
                    method = f'{scope}_{condition}'
                    payload = torch.load(OUT / f'S{subject:02d}_{method}_s{seed}_bundle.pt', weights_only=True)
                    model = ReportMuPrior(payload).eval()
                    side = model.mu_score(values)
                    probability = adjusted_probability(neural, side, payload['gain'], scope)
                    predictions[method][seed].append(probability)
                    per_method[method].append(float((probability.argmax(1) == labels).mean()))
                    current[method] = probability
                    if seed == chosen:
                        selected[method].append(probability)
                        if scope == 'hand_pair':
                            mask = labels < 2
                            mu_hand[condition]['correct'] += int(((side[mask, 0] > 0).astype(int) == labels[mask]).sum())
                            mu_hand[condition]['trials'] += int(mask.sum())
            np.savez(OUT / f'S{subject:02d}_s{seed}_test.npz', labels=labels, **current)
        for method, accuracy in per_method.items():
            best[method][f'S{subject:02d}'] = max(accuracy)
        print(f'S{subject:02d}', {method: round(max(accuracy) * 100, 2) for method, accuracy in per_method.items()}, flush=True)
    labels = np.concatenate(all_labels)
    subjects = np.repeat(SUBJECTS, 288)
    for method, seed_predictions in predictions.items():
        result['same_seed'][method] = {}
        for seed, per_subject in seed_predictions.items():
            probability = np.concatenate(per_subject)
            reference = np.concatenate(predictions['original'][seed])
            result['same_seed'][method][str(seed)] = scores(probability, labels, subjects)
            result['same_seed'][method][str(seed)]['delta_pp'] = 100 * float((probability.argmax(1) == labels).mean()
                                                                          - (reference.argmax(1) == labels).mean())
        probability = np.concatenate(selected[method])
        reference = np.concatenate(selected['original'])
        result['validation_selected'][method] = scores(probability, labels, subjects)
        result['validation_selected'][method]['paired_vs_original'] = paired(reference, probability, labels)
        result['best_per_subject'][method] = {
            'per_subject': best[method], 'accuracy': float(np.mean(list(best[method].values()))),
            'low4': float(np.mean([best[method][f'S{subject:02d}'] for subject in sorted(LOW)])),
            'high5': float(np.mean([best[method][f'S{subject:02d}'] for subject in SUBJECTS if subject not in LOW]))}
    result['mu_hand_crosssession'] = {condition: {'accuracy': value['correct'] / value['trials'], **value}
                                     for condition, value in mu_hand.items()}
    result['selected_gains'] = {
        method: {f'S{subject:02d}': selection['runs'][f'S{subject:02d}_{method}_s{selected_seeds[subject]}']['gain']
                 for subject in SUBJECTS} for method in predictions if method != 'original'}
    write_json(OUT / 'report_mu_prior.json', result)
    print('validation_selected', {method: {'accuracy': row['accuracy'], 'paired': row['paired_vs_original']}
                                   for method, row in result['validation_selected'].items()}, flush=True)
    print('mu_hand_crosssession', result['mu_hand_crosssession'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'evaluate'), required=True)
    parser.add_argument('--seed', type=int, default=42, choices=(42,))
    arguments = parser.parse_args()
    torch.set_num_threads(4)
    use_batched(True)
    OUT.mkdir(parents=True, exist_ok=True)
    {'prepare': prepare, 'evaluate': evaluate}[arguments.stage]()


if __name__ == '__main__':
    main()
