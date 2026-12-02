"""逐人原版 MAtt 的空间协方差旁路，个人选权与功率旁路消融。

prepare 只使用 T 训练/验证数据，保存完整推理模型和选权。
evaluate 在选择落盘后评估 E，原版与旁路共用完全相同的 MAtt 权重。
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from exp_individual_csp_init import (
    DATA, OUT, SEEDS, SUBJECTS, load_training, make_model,
    paired, probabilities, use_batched, write_json,
)

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
KINDS = ('full_covariance', 'channel_power')


def numpy_features(values, kind):
    centered = values.astype(np.float64) - values.mean(-1, keepdims=True)
    covariance = centered @ centered.transpose(0, 2, 1) / values.shape[-1]
    covariance *= 22 / np.trace(covariance, axis1=1, axis2=2)[:, None, None]
    if kind == 'channel_power':
        return np.log(np.diagonal(covariance, axis1=1, axis2=2))
    eigenvalues, vectors = np.linalg.eigh(covariance)
    logarithm = (vectors * np.log(eigenvalues.clip(1e-12))[:, None, :]) @ vectors.transpose(0, 2, 1)
    rows, columns = np.triu_indices(22)
    features = logarithm[:, rows, columns].copy()
    features[:, rows != columns] *= np.sqrt(2)
    return features


def nll(probability, labels):
    return float(-np.log(probability[np.arange(len(labels)), labels].clip(1e-15)).mean())


class SpatialBypass(torch.nn.Module):
    """固定 MAtt 与训练折拟合的空间读出融合，forward 返回四类 log 概率。"""

    def __init__(self, base_model, kind, mean, scale, coefficient, intercept, weight):
        super().__init__()
        self.matt = base_model
        self.kind = kind
        self.weight = weight
        for name, value in [('mean', mean), ('scale', scale),
                            ('coefficient', coefficient), ('intercept', intercept)]:
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float64))
        rows, columns = torch.triu_indices(22, 22)
        self.register_buffer('rows', rows)
        self.register_buffer('columns', columns)
        self.register_buffer('svec_scale', torch.where(rows == columns, 1.0, np.sqrt(2)).double())

    def spatial_probability(self, values):
        values = values[:, 0].double()
        centered = values - values.mean(-1, keepdim=True)
        covariance = centered @ centered.transpose(-1, -2) / values.shape[-1]
        covariance = covariance * (22 / covariance.diagonal(dim1=-2, dim2=-1).sum(-1))[:, None, None]
        if self.kind == 'channel_power':
            features = covariance.diagonal(dim1=-2, dim2=-1).log()
        else:
            # svec(log(C)) 保留完整空间协方差，非对角元素乘 sqrt(2)。
            eigenvalues, vectors = torch.linalg.eigh(covariance)
            logarithm = (vectors * eigenvalues.clamp_min(1e-12).log().unsqueeze(-2)) @ vectors.transpose(-1, -2)
            features = logarithm[:, self.rows, self.columns] * self.svec_scale
        standardized = (features - self.mean) / self.scale
        return (standardized @ self.coefficient.T + self.intercept).softmax(1)

    def forward(self, values):
        neural = self.matt(values).softmax(1).double()
        spatial = self.spatial_probability(values)
        # p_i = (1-w_i) p_MAtt + w_i p_spatial，w_i 由个人 T 验证集确定。
        probability = (1 - self.weight) * neural + self.weight * spatial
        return probability.clamp_min(1e-15).log()


def load_bundle(path):
    payload = torch.load(path, weights_only=True)
    model = make_model(payload['seed'])
    model.load_state_dict(payload['matt'])
    return SpatialBypass(model, payload['kind'], payload['mean'], payload['scale'],
                         payload['coefficient'], payload['intercept'], payload['weight']).cuda().eval()


def prepare():
    base_selection = json.loads((OUT / 'selection.json').read_text(encoding='utf-8'))
    specification = {
        'hypothesis': 'individual full spatial covariance supplies complementary class information to per-subject MAtt',
        'weights': WEIGHTS, 'fixed_weight_control': 0.5, 'kinds': KINDS,
        'selection': 'minimum personal T-validation NLL, ties favour smaller spatial weight',
        'estimation': 'same T-training252 labels as MAtt, train-only mean/scale and shrinkage LDA',
        'trigger': 'T-validation diagnostics, E not evaluated during this task before specification',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'parent_protocol': json.loads((OUT / 'protocol.json').read_text(encoding='utf-8')),
        'scope': 'exploratory on historically inspected E; w=1 is a standalone classical readout',
    }
    write_json(OUT / 'spatial_protocol.json', specification)
    selections = {'base_seed_selection': base_selection, 'runs': {}, 'inference_max_error': 0.0}
    for subject in SUBJECTS:
        values, labels, training, validation = load_training(subject)
        validation_tensor = torch.tensor(values[validation, None], device='cuda')
        for kind in KINDS:
            features = numpy_features(values, kind)
            mean, scale = features[training].mean(0), features[training].std(0) + 1e-6
            classifier = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(
                (features[training] - mean) / scale, labels[training])
            spatial = classifier.predict_proba((features[validation] - mean) / scale)
            for seed in SEEDS:
                tag = f'S{subject:02d}_{kind}_s{seed}'
                base_tag = f'S{subject:02d}_original_s{seed}'
                neural = np.load(OUT / f'{base_tag}_validation.npy')
                curve = [(weight, nll((1 - weight) * neural + weight * spatial, labels[validation]))
                         for weight in WEIGHTS]
                weight, loss = min(curve, key=lambda item: item[1])
                state = torch.load(OUT / f'{base_tag}.pt', weights_only=True)
                payload = {'subject': subject, 'seed': seed, 'kind': kind, 'weight': weight,
                           'mean': torch.tensor(mean), 'scale': torch.tensor(scale),
                           'coefficient': torch.tensor(classifier.coef_),
                           'intercept': torch.tensor(classifier.intercept_), 'matt': state}
                bundle = OUT / f'{tag}_bundle.pt'
                torch.save(payload, bundle)
                inference_model = load_bundle(bundle)
                actual = probabilities(inference_model, validation_tensor)
                expected = (1 - weight) * neural + weight * spatial
                np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-4)
                selections['inference_max_error'] = max(selections['inference_max_error'], float(np.max(np.abs(actual - expected))))
                selections['runs'][tag] = {'weight': weight, 'val_loss': loss, 'val_curve': curve,
                                          'spatial_val_acc': float((spatial.argmax(1) == labels[validation]).mean()),
                                          'val_acc': float((expected.argmax(1) == labels[validation]).mean())}
                print(tag, 'weight', weight, 'val_loss', round(loss, 4), flush=True)
    write_json(OUT / 'spatial_selection.json', selections)


def evaluate():
    selection = json.loads((OUT / 'spatial_selection.json').read_text(encoding='utf-8'))
    result = {'selection': selection, 'per_run': {}, 'validation_selected_seed': {}, 'pooled_same_seed': {}}
    pooled = {seed: {} for seed in SEEDS}
    selected_pooled = {}
    for subject in SUBJECTS:
        source = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat')
        values = torch.tensor(source['x_test'][:, None, :, 124:562].astype(np.float32), device='cuda')
        labels = source['y_test'].reshape(-1).astype(np.int64)
        selected_seed = int(selection['base_seed_selection'][f'S{subject:02d}_original'].split('_s')[-1])
        for seed in SEEDS:
            base_tag = f'S{subject:02d}_original_s{seed}'
            base_model = make_model(seed)
            base_model.load_state_dict(torch.load(OUT / f'{base_tag}.pt', weights_only=True))
            reference = probabilities(base_model, values)
            predictions = {'original': reference}
            for kind in KINDS:
                tag = f'S{subject:02d}_{kind}_s{seed}'
                model = load_bundle(OUT / f'{tag}_bundle.pt')
                with torch.no_grad():
                    spatial = torch.cat([model.spatial_probability(values[start:start + 128]).cpu()
                                         for start in range(0, len(values), 128)]).numpy()
                weight = selection['runs'][tag]['weight']
                predictions[kind] = (1 - weight) * reference + weight * spatial
                if kind == 'full_covariance':
                    predictions['full_fixed'] = 0.5 * reference + 0.5 * spatial
                    predictions['spatial_only'] = spatial
            summaries = {}
            for variant, prediction in predictions.items():
                summaries[variant] = {'accuracy': float((prediction.argmax(1) == labels).mean()),
                                      'paired_vs_original': paired(reference, prediction, labels)}
                pooled[seed].setdefault(variant, []).append(prediction)
                if seed == selected_seed:
                    selected_pooled.setdefault(variant, []).append(prediction)
            result['per_run'][base_tag] = summaries
            np.savez(OUT / f'S{subject:02d}_bypass_s{seed}_test.npz', labels=labels, **predictions)
            if seed == selected_seed:
                result['validation_selected_seed'][f'S{subject:02d}'] = {'seed': seed, 'variants': summaries}
        print(f'S{subject:02d}', json.dumps(result['validation_selected_seed'][f'S{subject:02d}']), flush=True)
    all_labels = np.concatenate([loadmat(DATA / f'BCIC_S{subject:02d}_E.mat')['y_test'].reshape(-1).astype(np.int64)
                                 for subject in SUBJECTS])
    for seed in SEEDS:
        reference = np.concatenate(pooled[seed]['original'])
        result['pooled_same_seed'][str(seed)] = {
            variant: {'accuracy': float((np.concatenate(predictions).argmax(1) == all_labels).mean()),
                      'paired_vs_original': paired(reference, np.concatenate(predictions), all_labels)}
            for variant, predictions in pooled[seed].items()}
    reference = np.concatenate(selected_pooled['original'])
    result['pooled_validation_selected_seed'] = {
        variant: {'accuracy': float((np.concatenate(predictions).argmax(1) == all_labels).mean()),
                  'paired_vs_original': paired(reference, np.concatenate(predictions), all_labels)}
        for variant, predictions in selected_pooled.items()}
    write_json(OUT / 'individual_spatial_bypass.json', result)
    print('Pooled', json.dumps(result['pooled_validation_selected_seed']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'evaluate'), required=True)
    parser.add_argument('--seed', type=int, default=42, choices=(42,))
    arguments = parser.parse_args()
    torch.set_num_threads(4)
    use_batched(True)
    {'prepare': prepare, 'evaluate': evaluate}[arguments.stage]()


if __name__ == '__main__':
    main()
