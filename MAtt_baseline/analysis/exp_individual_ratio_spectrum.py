"""将已有类协方差比谱直接用于逐人MAtt判别，谱值错配隔离材料贡献。

prepare阶段仅使用T。evaluate在全部T标定选择保存后评价E。
固定本人广义特征向量，只替换lambda，区别于替换整个个人分类器。
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.linalg import eigh
from scipy.special import softmax

from exp_individual_csp_init import (
    ROOT, DATA, OUT as BASELINES, SUBJECTS, SEEDS, load_training,
    make_model, paired, use_batched, write_json,
)

OUT = ROOT / 'MAtt_baseline/results/individual_ratio_spectrum'
PAIRS = tuple(itertools.combinations(range(4), 2))
CONDITIONS = ('personal', 'pooled', 'donor', 'flat')
GAINS = (0.0, 0.25, 0.5, 1.0, 2.0)
LOW = {2, 4, 5, 6}


def covariance(values):
    values = values.astype(np.float64)
    centered = values - values.mean(-1, keepdims=True)
    return centered @ centered.transpose(0, 2, 1) / (values.shape[-1] - 1)


def measure(values, labels, training):
    cov = covariance(values)
    means = np.stack([cov[training[labels[training] == c]].mean(0) for c in range(4)])
    eigenvalues, basis = [], []
    for a, b in PAIRS:
        # C_b W = C_a W Lambda，W^T C_a W = I。
        spectrum, vectors = eigh(means[b], means[a])
        assert spectrum.min() > 0
        np.testing.assert_allclose(vectors.T @ means[a] @ vectors, np.eye(22), atol=1e-8)
        eigenvalues.append(spectrum)
        basis.append(vectors)
    return cov, means, np.stack(eigenvalues), np.stack(basis)


def spectral_score(cov, basis, spectrum):
    score = np.zeros((len(cov), 4))
    for pair, (a, b) in enumerate(PAIRS):
        projected = np.einsum('di,nde,ei->ni', basis[pair], cov, basis[pair])
        # 对每个试次的未知整体幅度取极大似然，判别量仅依赖M谱形状。
        # tr(C_b^-1 C)/tr(C_a^-1 C) = sum(q_j/lambda_j)/sum(q_j)。
        relative_trace = (projected / spectrum[pair]).sum(1) / projected.sum(1)
        contrast = -0.5 * (np.log(spectrum[pair]).sum() + 22 * np.log(relative_trace))
        score[:, b] += contrast / 4
        score[:, a] -= contrast / 4
    return score


def revised_probability(neural, score, gain):
    if gain == 0:
        return neural.copy()
    return softmax(np.log(np.maximum(neural.astype(np.float64), 1e-15)) + gain * score, axis=1)


def spectrum_floor(measurements):
    profiles = np.stack([np.log(measurements[s]['spectrum']) for s in SUBJECTS])
    shapes = profiles - profiles.mean(-1, keepdims=True)
    noise, shape_noise = [], []
    for subject, measured in measurements.items():
        rng = np.random.default_rng(42 + subject)
        cov, labels, training = measured['cov'], measured['labels'], measured['training']
        repetitions, shape_repetitions = [], []
        for repeat in range(10):
            groups = [[], []]
            for c in range(4):
                order = rng.permutation(training[labels[training] == c])
                for index, subset in enumerate(np.array_split(order, 2)):
                    groups[index].append(cov[subset].mean(0))
            halves = [np.stack([np.log(eigh(g[b], g[a], eigvals_only=True)) for a, b in PAIRS]) for g in groups]
            repetitions.append(np.sqrt(np.mean((halves[0] - halves[1]) ** 2, axis=1)))
            centered = [half - half.mean(-1, keepdims=True) for half in halves]
            shape_repetitions.append(np.sqrt(np.mean((centered[0] - centered[1]) ** 2, axis=1)))
        noise.append(np.mean(repetitions, axis=0))
        shape_noise.append(np.mean(shape_repetitions, axis=0))
    between = np.mean([np.sqrt(np.mean((profiles[a] - profiles[b]) ** 2, axis=1))
                       for a, b in itertools.combinations(range(9), 2)], axis=0)
    floor = np.mean(noise, axis=0)
    shape_between = np.mean([np.sqrt(np.mean((shapes[a] - shapes[b]) ** 2, axis=1))
                             for a, b in itertools.combinations(range(9), 2)], axis=0)
    shape_floor = np.mean(shape_noise, axis=0)
    result = {'scope': 'raw official438 covariances, Ttrain252 only,10 half splits/person',
              'pairs': PAIRS, 'between_pairwise_log_spectrum_rms': between.tolist(),
              'mean_half_split_rms': floor.tolist(), 'between_over_half_ratio': (between / floor).tolist(),
              'mean_between': float(between.mean()), 'mean_half': float(floor.mean()),
              'ratio_of_means': float(between.mean() / floor.mean()),
              'shape_mean_between': float(shape_between.mean()),
              'shape_mean_half': float(shape_floor.mean()),
              'shape_ratio_of_means': float(shape_between.mean() / shape_floor.mean()),
              'interpretation': 'half split uses fewer trials than full class means; current input configuration differs from original pkl report'}
    write_json(OUT / 'T_spectrum_retest.json', result)


def prepare():
    protocol = {
        'analysis_source': 'rotation_invariance class covariance ratio spectra, reestimated on official Ttrain252',
        'subjects': SUBJECTS, 'seeds': SEEDS,
        'input': 'same official128Hz author438 points; no extra input or preprocessing',
        'hypothesis': 'individual class-ratio spectra improve decoding beyond original MAtt and common/mismatched spectra',
        'model': 'frozen original MAtt plus Gaussian pairwise ratio-spectrum score with trial amplitude profiled out',
        'statistic': 'generalized eigenvalues of class mean covariances; own W kept in every control',
        'controls': 'leave-person-out mean log spectrum, cyclic next-person spectrum, own geometric-mean flattened spectrum',
        'calibration': 'one pooled324 Tval gain per condition per seed, grid0/.25/.5/1/2, tie smaller',
        'primary_control': 'all four spectra use gain selected for personal spectrum, so only eigenvalues vary',
        'secondary_control': 'also report each control with its own Tval-retuned gain, descriptively',
        'scale': 'own matched spectrum score standard deviation on Ttrain, reused unchanged in all conditions',
        'pairing': 'all conditions use same original Tval-selected seed for each person',
        'primary_tests': 'personal vs original/pooled/donor/flat, exact subject sign flips, Holm4',
        'scope': 'exploratory, historical E already repeatedly inspected; current T choices precede current E',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write_json(OUT / 'protocol.json', protocol)
    measurements = {}
    for subject in SUBJECTS:
        x, y, training, validation = load_training(subject)
        cov, means, spectrum, basis = measure(x, y, training)
        matched = spectral_score(cov, basis, spectrum)
        precision = np.linalg.inv(means)
        trace = np.einsum('cij,nji->nc', precision, cov)
        dense = -0.5 * (np.linalg.slogdet(means)[1][None] + 22 * np.log(trace / 22))
        dense -= dense.mean(1, keepdims=True)
        np.testing.assert_allclose(matched, dense, atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(spectral_score(cov[:8], basis, np.ones_like(spectrum)), 0, atol=0)
        scale = max(float(matched[training].std()), 1e-12)
        measurements[subject] = {'cov': cov, 'means': means, 'spectrum': spectrum,
                                 'basis': basis, 'scale': scale, 'training': training,
                                 'validation': validation, 'labels': y}
    spectrum_floor(measurements)
    selections, validation_scores, hashes = {}, {}, {}
    for subject, measured in measurements.items():
        other = [measurements[s]['spectrum'] for s in SUBJECTS if s != subject]
        donor = measurements[subject % 9 + 1]['spectrum']
        personal = measured['spectrum']
        flat = np.exp(np.log(personal).mean(1, keepdims=True)) * np.ones_like(personal)
        spectra = {'personal': personal, 'pooled': np.exp(np.log(other).mean(0)),
                   'donor': donor, 'flat': flat}
        np.testing.assert_allclose(np.log(flat).sum(1), np.log(personal).sum(1), atol=1e-10)
        np.testing.assert_allclose(spectral_score(measured['cov'][:8], measured['basis'], flat), 0, atol=1e-10)
        scores = {condition: spectral_score(measured['cov'], measured['basis'], values) / measured['scale']
                  for condition, values in spectra.items()}
        validation_scores[subject] = scores
        np.savez(OUT / f'S{subject:02d}_measurement.npz', means=measured['means'], basis=measured['basis'],
                 scale=measured['scale'], training=measured['training'], validation=measured['validation'],
                 **{f'{name}_spectrum': value for name, value in spectra.items()})
        print(f'S{subject:02d}', 'spectra prepared', 'own score scale', measured['scale'], flush=True)
        for seed in SEEDS:
            for suffix in ('.pt', '_test.npz'):
                path = BASELINES / f'S{subject:02d}_original_s{seed}{suffix}'
                hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for seed in SEEDS:
        for condition in CONDITIONS:
            curve = []
            for gain in GAINS:
                losses = []
                for subject, measured in measurements.items():
                    validation = measured['validation']
                    neural = np.load(BASELINES / f'S{subject:02d}_original_s{seed}_validation.npy')
                    score = validation_scores[subject][condition][validation]
                    probability = revised_probability(neural, score, gain)
                    labels = measured['labels'][validation]
                    losses.extend(-np.log(np.maximum(probability[np.arange(36), labels], 1e-15)))
                curve.append([gain, float(np.mean(losses))])
            gain, loss = min(curve, key=lambda entry: (entry[1], entry[0]))
            selections[f'{condition}_s{seed}'] = {'gain': gain, 'T_val_loss': loss, 'curve': curve}
            print(condition, seed, selections[f'{condition}_s{seed}'], flush=True)
    write_json(OUT / 'selection.json', selections)
    write_json(OUT / 'baseline_sha256.json', hashes)
    write_json(OUT / 'self_checks.json', {'profile_Gaussian_pair_scores_equal_dense_class_scores_all9': True,
               'unit_spectrum_score_exact_zero': True, 'flat_spectrum_logdet_preserved': True,
               'flat_spectrum_score_zero': True,
               'only_spectrum_changes_across_conditions': True})


class SpectrumCorrectedMAtt(torch.nn.Module):
    """固定原版权重，追加类比谱判别项，forward返回四类log概率。"""
    def __init__(self, subject, seed, condition='personal', retuned=False):
        super().__init__()
        self.neural = make_model(seed)
        self.neural.load_state_dict(torch.load(BASELINES / f'S{subject:02d}_original_s{seed}.pt', weights_only=True))
        measured = np.load(OUT / f'S{subject:02d}_measurement.npz')
        self.basis, self.spectrum = measured['basis'], measured[f'{condition}_spectrum']
        self.scale = float(measured['scale'])
        gain_condition = condition if retuned else 'personal'
        self.gain = json.loads((OUT / 'selection.json').read_text())[f'{gain_condition}_s{seed}']['gain']
        self.eval()

    def forward(self, values):
        neural_input = values if len(values) > 1 else values.repeat(2, 1, 1, 1)
        with torch.no_grad():
            neural = self.neural(neural_input).softmax(1).cpu().numpy()[:len(values)]
        cov = covariance(values[:, 0].detach().cpu().numpy())
        score = spectral_score(cov, self.basis, self.spectrum) / self.scale
        probability = revised_probability(neural, score, self.gain)
        return torch.tensor(np.log(np.maximum(probability, 1e-15)), device=values.device)


def summary(probability, labels, identities):
    correct = probability.argmax(1) == labels
    low = np.isin(identities, tuple(LOW))
    return {'accuracy': float(correct.mean()), 'low4': float(correct[low].mean()),
            'high5': float(correct[~low].mean()),
            'per_subject': {f'S{s:02d}': float(correct[identities == s].mean()) for s in SUBJECTS}}


def evaluate():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    assert protocol['source_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    selections = json.loads((OUT / 'selection.json').read_text())
    original = json.loads((BASELINES / 'selection.json').read_text())
    arms = ('original', *CONDITIONS)
    selected = {arm: [] for arm in arms}
    retuned = {arm: [] for arm in arms}
    by_seed = {seed: {arm: [] for arm in arms} for seed in SEEDS}
    labels_all = []
    for subject in SUBJECTS:
        source = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat')
        values = source['x_test'][:, :, 124:562].astype(np.float32)
        labels = source['y_test'].reshape(-1).astype(np.int64)
        labels_all.append(labels)
        measured = np.load(OUT / f'S{subject:02d}_measurement.npz')
        cov = covariance(values)
        scores = {condition: spectral_score(cov, measured['basis'], measured[f'{condition}_spectrum']) / float(measured['scale'])
                  for condition in CONDITIONS}
        output = {'labels': labels}
        for seed in SEEDS:
            neural = np.load(BASELINES / f'S{subject:02d}_original_s{seed}_test.npz')['probability']
            result = {'original': neural}
            secondary = {'original': neural}
            for condition in CONDITIONS:
                gain = selections[f'personal_s{seed}']['gain']
                result[condition] = revised_probability(neural, scores[condition], gain)
                secondary[condition] = revised_probability(
                    neural, scores[condition], selections[f'{condition}_s{seed}']['gain'])
            for arm, probability in result.items():
                assert np.isfinite(probability).all()
                np.testing.assert_allclose(probability.sum(1), 1, atol=1e-6)
                output[f'{arm}_s{seed}'] = probability
                output[f'retuned_{arm}_s{seed}'] = secondary[arm]
                by_seed[seed][arm].append(probability)
                if original[f'S{subject:02d}_original'].endswith(f'_s{seed}'):
                    selected[arm].append(probability)
                    retuned[arm].append(secondary[arm])
        np.savez(OUT / f'S{subject:02d}_predictions.npz', **output)
    labels, identities = np.concatenate(labels_all), np.repeat(SUBJECTS, 288)
    predictions = {arm: np.concatenate(value) for arm, value in selected.items()}
    result = {'scope': 'same original T-selected seed, pooled T-validation scalar calibration, exploratory E',
              'validation_selected': {arm: summary(p, labels, identities) for arm, p in predictions.items()},
              'retuned_controls': {arm: summary(np.concatenate(p), labels, identities) for arm, p in retuned.items()},
              'same_seed': {}, 'descriptive_best3': {}, 'primary_tests': {}}
    for seed, values in by_seed.items():
        result['same_seed'][str(seed)] = {arm: summary(np.concatenate(p), labels, identities) for arm, p in values.items()}
    for arm in arms:
        per = {f'S{s:02d}': max(result['same_seed'][str(seed)][arm]['per_subject'][f'S{s:02d}'] for seed in SEEDS) for s in SUBJECTS}
        result['descriptive_best3'][arm] = {'accuracy': float(np.mean(list(per.values()))), 'per_subject': per}
    signs = np.array(list(itertools.product((-1, 1), repeat=9)))
    for control in ('original', 'pooled', 'donor', 'flat'):
        a = result['validation_selected']['personal']['per_subject']
        b = result['validation_selected'][control]['per_subject']
        difference = np.array([a[f'S{s:02d}'] - b[f'S{s:02d}'] for s in SUBJECTS])
        null = (signs * difference).mean(1)
        result['primary_tests'][control] = {**paired(predictions[control], predictions['personal'], labels),
            'subject_signflip_p': float((np.abs(null) >= abs(difference.mean()) - 1e-12).mean())}
    adjusted = 0
    for rank, control in enumerate(sorted(result['primary_tests'], key=lambda k: result['primary_tests'][k]['subject_signflip_p'])):
        row = result['primary_tests'][control]
        adjusted = max(adjusted, (4 - rank) * row['subject_signflip_p'])
        row['subject_holm4_p'] = min(1.0, adjusted)
    write_json(OUT / 'ratio_spectrum.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('prepare', 'evaluate'), required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    assert args.seed == 42
    torch.set_num_threads(1)
    use_batched(True)
    OUT.mkdir(parents=True, exist_ok=True)
    {'prepare': prepare, 'evaluate': evaluate}[args.stage]()
