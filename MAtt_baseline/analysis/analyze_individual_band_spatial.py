"""逐人 MAtt 的固定频段空间类差分旁路，T 内选权后评估 E。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from exp_individual_csp_init import (
    ROOT, DATA, OUT as BASELINES, SUBJECTS, SEEDS, load_training,
    make_model, paired, probabilities, spatial_directions, use_batched, write_json,
)

OUT = ROOT / 'MAtt_baseline' / 'results' / 'individual_band_spatial'
BANDS = ((4, 8), (8, 13), (13, 20), (20, 30), (30, 40))
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
KINDS = ('individual_csp', 'shuffled_csp', 'channel_power')


def band_features(values, filters, directions):
    features = []
    for index, coefficients in enumerate(filters):
        filtered = sosfiltfilt(coefficients.copy(), values.astype(np.float64), axis=-1)
        projected = np.einsum('kc,nct->nkt', directions[index], filtered)
        features.append(np.log(np.maximum(projected.var(-1), 1e-20)))
    return np.concatenate(features, axis=1)


class BandSpatialDecoder(torch.nn.Module):
    """原版 MAtt 与固定频段空间读出的完整推理模型，输入 N×1×22×438。"""

    def __init__(self, payload):
        super().__init__()
        self.matt = make_model(payload['seed'])
        self.matt.load_state_dict(payload['matt'])
        self.weight = payload['weight']
        for name in ('filters', 'directions', 'mean', 'scale', 'coefficient', 'intercept'):
            self.register_buffer(name, payload[name].double().cpu())

    def side_probability(self, values):
        # IIR 零相位层固定，CPU float64 与 prepare 中的确定性变换一致。
        features = band_features(values[:, 0].detach().cpu().numpy(),
                                 self.filters.cpu().numpy(), self.directions.cpu().numpy())
        features = torch.tensor(features, dtype=torch.float64, device=values.device)
        standardized = (features - self.mean.to(values.device)) / self.scale.to(values.device)
        return (standardized @ self.coefficient.to(values.device).T + self.intercept.to(values.device)).softmax(1)

    def forward(self, values):
        neural = self.matt(values).softmax(1).double()
        probability = (1 - self.weight) * neural + self.weight * self.side_probability(values)
        return probability.clamp_min(1e-15).log()


def prepare():
    specification = {
        'subjects': SUBJECTS, 'seeds': SEEDS, 'bands_hz': BANDS, 'sample_rate': 128,
        'weights': WEIGHTS, 'kinds': KINDS, 'filter_order': 4,
        'data': 'same official438-point input and author training252/validation36 split as paired original MAtt',
        'hypothesis': 'individual frequency-spatial class contrasts supply complementary information',
        'csp': 'training-only OVR, relative ridge.05, two eigenvectors at each end per class, 16 per band',
        'controls': 'fixed weight.5, training-label-shuffled CSP, per-channel power at the same bands',
        'selection': 'personal validation NLL, ties favour smaller weight; baseline seed selected by baseline validation',
        'scope': 'second exploratory hypothesis after inspecting first experiment E results',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'parent_protocol': json.loads((BASELINES / 'protocol.json').read_text(encoding='utf-8')),
    }
    write_json(OUT / 'protocol.json', specification)
    filters = np.stack([butter(4, band, btype='bandpass', fs=128, output='sos') for band in BANDS])
    selection = {'runs': {}, 'inference_max_error': 0.0,
                 'baseline_selection': json.loads((BASELINES / 'selection.json').read_text(encoding='utf-8'))}
    for subject in SUBJECTS:
        values, labels, training, validation = load_training(subject)
        shuffled = np.random.default_rng(10000 + subject).permutation(labels[training])
        banks = {kind: [] for kind in KINDS}
        for coefficients in filters:
            filtered = sosfiltfilt(coefficients, values[training].astype(np.float64), axis=-1)
            banks['individual_csp'].append(spatial_directions(filtered, labels[training])[:16])
            banks['shuffled_csp'].append(spatial_directions(filtered, shuffled)[:16])
            banks['channel_power'].append(np.eye(22))
        for kind in KINDS:
            directions = np.stack(banks[kind])
            features = band_features(values, filters, directions)
            mean, scale = features[training].mean(0), features[training].std(0) + 1e-6
            classifier = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(
                (features[training] - mean) / scale, labels[training])
            spatial = classifier.predict_proba((features[validation] - mean) / scale)
            for seed in SEEDS:
                tag = f'S{subject:02d}_{kind}_s{seed}'
                base_tag = f'S{subject:02d}_original_s{seed}'
                neural = np.load(BASELINES / f'{base_tag}_validation.npy')
                curve = []
                for weight in WEIGHTS:
                    probability = (1 - weight) * neural + weight * spatial
                    loss = float(-np.log(probability[np.arange(len(validation)), labels[validation]].clip(1e-15)).mean())
                    curve.append((weight, loss))
                weight, loss = min(curve, key=lambda item: item[1])
                arrays = {'filters': filters, 'directions': directions, 'mean': mean, 'scale': scale,
                          'coefficient': classifier.coef_, 'intercept': classifier.intercept_}
                payload = {key: torch.tensor(value) for key, value in arrays.items()}
                payload.update({'subject': subject, 'seed': seed, 'weight': weight, 'kind': kind,
                                'matt': torch.load(BASELINES / f'{base_tag}.pt', weights_only=True)})
                path = OUT / f'{tag}_bundle.pt'
                torch.save(payload, path)
                model = BandSpatialDecoder(torch.load(path, weights_only=True)).eval()
                actual = probabilities(model, torch.tensor(values[validation, None], device='cuda'))
                expected = (1 - weight) * neural + weight * spatial
                np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-4)
                selection['inference_max_error'] = max(selection['inference_max_error'], float(np.abs(actual - expected).max()))
                selection['runs'][tag] = {'weight': weight, 'val_loss': loss, 'curve': curve,
                                          'spatial_val_acc': float((spatial.argmax(1) == labels[validation]).mean())}
                print(tag, selection['runs'][tag], flush=True)
    write_json(OUT / 'selection.json', selection)


def evaluate():
    selection = json.loads((OUT / 'selection.json').read_text(encoding='utf-8'))
    result = {'selection': selection, 'per_run': {}, 'validation_selected_seed': {}, 'pooled_same_seed': {}}
    pooled = {seed: {} for seed in SEEDS}
    selected = {}
    all_labels = []
    for subject in SUBJECTS:
        source = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat')
        values = torch.tensor(source['x_test'][:, None, :, 124:562].astype(np.float32), device='cuda')
        labels = source['y_test'].reshape(-1).astype(np.int64)
        all_labels.append(labels)
        selected_seed = int(selection['baseline_selection'][f'S{subject:02d}_original'].split('_s')[-1])
        for seed in SEEDS:
            reference = np.load(BASELINES / f'S{subject:02d}_original_s{seed}_test.npz')['probability']
            predictions = {'original': reference}
            for kind in KINDS:
                model = BandSpatialDecoder(torch.load(OUT / f'S{subject:02d}_{kind}_s{seed}_bundle.pt', weights_only=True)).eval()
                with torch.no_grad():
                    spatial = torch.cat([model.side_probability(values[start:start + 128]).cpu()
                                         for start in range(0, len(values), 128)]).numpy()
                weight = selection['runs'][f'S{subject:02d}_{kind}_s{seed}']['weight']
                predictions[kind] = (1 - weight) * reference + weight * spatial
                if kind == 'individual_csp':
                    predictions['fixed_weight'] = 0.5 * reference + 0.5 * spatial
                    predictions['spatial_only'] = spatial
            summaries = {}
            for variant, probability in predictions.items():
                summaries[variant] = {'accuracy': float((probability.argmax(1) == labels).mean()),
                                      'paired_vs_original': paired(reference, probability, labels)}
                pooled[seed].setdefault(variant, []).append(probability)
                if seed == selected_seed:
                    selected.setdefault(variant, []).append(probability)
            result['per_run'][f'S{subject:02d}_s{seed}'] = summaries
            np.savez(OUT / f'S{subject:02d}_s{seed}_test.npz', labels=labels, **predictions)
            if seed == selected_seed:
                result['validation_selected_seed'][f'S{subject:02d}'] = {'seed': seed, 'variants': summaries}
        print(f'S{subject:02d}', json.dumps(result['validation_selected_seed'][f'S{subject:02d}']), flush=True)
    labels = np.concatenate(all_labels)
    for seed, variants in pooled.items():
        reference = np.concatenate(variants['original'])
        result['pooled_same_seed'][str(seed)] = {
            variant: {'accuracy': float((np.concatenate(predictions).argmax(1) == labels).mean()),
                      'paired_vs_original': paired(reference, np.concatenate(predictions), labels)}
            for variant, predictions in variants.items()}
    reference = np.concatenate(selected['original'])
    result['pooled_validation_selected_seed'] = {
        variant: {'accuracy': float((np.concatenate(predictions).argmax(1) == labels).mean()),
                  'paired_vs_original': paired(reference, np.concatenate(predictions), labels)}
        for variant, predictions in selected.items()}
    write_json(OUT / 'individual_band_spatial.json', result)
    print('Pooled', json.dumps(result['pooled_validation_selected_seed']), flush=True)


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
