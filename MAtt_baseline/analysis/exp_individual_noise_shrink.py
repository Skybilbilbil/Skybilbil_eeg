"""九人逐人 MAtt：由训练折劈半协方差差异设置谱收缩强度。

测量用已冻结原版编码器和T训练252试次。三臂为个人估计、九人均值、
循环他人估计；新模型与原版同初值、同训练批顺序及同350轮预算。
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from exp_individual_csp_init import (
    ROOT, DATA, OUT as BASELINES, SUBJECTS, SEEDS, StiefelParameter,
    MixOptimizer, load_training, make_model, probabilities, paired, use_batched, write_json,
)

OUT = ROOT / 'MAtt_baseline' / 'results' / 'individual_noise_shrink'
ARMS = ('individual', 'cohort_mean', 'donor')
EPOCHS = 350
LOW = {2, 4, 5, 6}


def shrink(covariance, weight):
    dimension = covariance.shape[-1]
    mean = covariance.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
    target = mean * torch.eye(dimension, dtype=covariance.dtype, device=covariance.device)
    return (1 - weight) * covariance + weight * target


def attach_shrink(model, weight):
    def transform(module, arguments, covariance):
        return shrink(covariance, weight)
    return model.ract1.register_forward_hook(transform)


def load_model(path):
    payload = torch.load(path, weights_only=True)
    model = make_model(payload['seed'])
    model.load_state_dict(payload['state'])
    attach_shrink(model, payload['weight'])
    return model


def normalized_covariance(values):
    centered = values - values.mean(-1, keepdim=True)
    covariance = centered @ centered.transpose(-1, -2) / (values.shape[-1] - 1)
    return covariance / covariance.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]


def measure():
    torch.manual_seed(42)
    random = torch.randn(4, 20, 30, dtype=torch.float64, device='cuda')
    covariance = random @ random.transpose(-1, -2)
    output = shrink(covariance, 0.3)
    expected = 0.7 * torch.linalg.eigvalsh(covariance) + 0.3 * covariance.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None]
    torch.testing.assert_close(torch.linalg.eigvalsh(output), expected, atol=1e-10, rtol=1e-10)
    model = make_model(42).eval()
    values = torch.randn(4, 1, 22, 438, device='cuda')
    with torch.no_grad():
        original = model(values)
        handle = attach_shrink(model, 0)
        identity = model(values)
    torch.testing.assert_close(original, identity, atol=0, rtol=0)
    handle.remove()
    alpha = json.loads((ROOT / 'MAtt_baseline/results/report_mu_prior/measurement.json').read_text(encoding='utf-8'))
    measurements = {}
    for subject in SUBJECTS:
        values, _, training, _ = load_training(subject)
        checkpoint = BASELINES / f'S{subject:02d}_original_s42.pt'
        model = make_model(42).eval()
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
        cycle = int(round(128 / alpha[f'S{subject:02d}']['alpha_peak_hz']))
        noise, spread = [], []
        with torch.no_grad():
            tensor = torch.tensor(values[training, None], device='cuda')
            features = model.Bn2(model.conv2(model.Bn1(model.conv1(tensor)))).squeeze(2)
            windows = model.ract1.patch_len(features.shape[-1], 3)
            for window in torch.split(features, windows, dim=-1):
                index = torch.arange(window.shape[-1], device='cuda')
                mask = (index // cycle) % 2 == 0
                first, second = window[:, :, mask], window[:, :, ~mask]
                a, b = normalized_covariance(first), normalized_covariance(second)
                full = normalized_covariance(window)
                # 平稳且两半近似独立时，整窗噪声方差约为 nA*nB/n² ||CA-CB||²。
                factor = first.shape[-1] * second.shape[-1] / window.shape[-1] ** 2
                noise.append((factor * (a - b).square().sum((-1, -2))).cpu().numpy())
                spread.append((full - torch.eye(20, device='cuda')[None] / 20).square().sum((-1, -2)).cpu().numpy())
        noise_mean, spread_mean = float(np.concatenate(noise).mean()), float(np.concatenate(spread).mean())
        # 风险近似 R(lambda)=(1-lambda)^2 V+lambda^2 B，lambda*=V/(V+B)。
        weight = float(np.clip(noise_mean / spread_mean, 0, 1))
        measurements[f'S{subject:02d}'] = {
            'weight': weight, 'noise_proxy': noise_mean, 'anisotropy': spread_mean,
            'block_samples': cycle, 'alpha_peak_hz': alpha[f'S{subject:02d}']['alpha_peak_hz'],
            'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }
        print(f'S{subject:02d}', measurements[f'S{subject:02d}'], flush=True)
    mean_weight = float(np.mean([row['weight'] for row in measurements.values()]))
    write_json(OUT / 'noise_budget.json', {'subjects': measurements, 'cohort_mean_weight': mean_weight,
                                         'zero_weight_logits_max_error': float((original - identity).abs().max()),
                                         'assumptions': 'alternating alpha-cycle blocks approximately stationary and independent; trace-normalized covariance linearization'})


def train():
    budget = json.loads((OUT / 'noise_budget.json').read_text(encoding='utf-8'))
    protocol = {
        'subjects': SUBJECTS, 'seeds': SEEDS, 'arms': ARMS, 'epochs': EPOCHS,
        'data': 'same official438point input, author T-training252/validation36, E288',
        'optimizer': 'upstream MixOptimizer(Adam), lr.0005, wd.1, batch128 including remainder',
        'measurement': 'seed42 frozen baseline frontend, T-training alternating-alpha-cycle half covariances',
        'weight': 'mean half covariance difference variance proxy / mean squared distance to isotropic covariance, clipped0-1',
        'calibration': 'relative individual noise ratios rescaled to cohort mean.05, the existing shared shrinkage reference; raw ratios include genuine within-window nonstationarity',
        'controls': 'constant weight.05, cyclic next-person relative noise weight',
        'selection': 'minimum T-validation NLL every epoch, then seed by T-validation NLL',
        'scope': 'exploratory, current E already inspected in earlier hypotheses',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'noise_budget': budget,
    }
    write_json(OUT / 'protocol.json', protocol)
    calibration = 0.05 / budget['cohort_mean_weight']
    records = {}
    for subject in SUBJECTS:
        values, labels, training, validation = load_training(subject)
        tensor = torch.tensor(values[:, None], device='cuda')
        target = torch.tensor(labels, device='cuda')
        weights = {'individual': calibration * budget['subjects'][f'S{subject:02d}']['weight'],
                   'cohort_mean': 0.05,
                   'donor': calibration * budget['subjects'][f'S{subject % 9 + 1:02d}']['weight']}
        for seed in SEEDS:
            for arm in ARMS:
                tag = f'S{subject:02d}_{arm}_s{seed}'
                record_file = OUT / f'{tag}_training.json'
                if record_file.exists():
                    records[tag] = json.loads(record_file.read_text(encoding='utf-8'))
                    continue
                started = time.time()
                model = make_model(seed)
                attach_shrink(model, weights[arm])
                optimizer = MixOptimizer(torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=0.1))
                rng = np.random.default_rng(seed)
                best_loss, best_epoch, best_state = float('inf'), None, None
                curve = []
                for epoch in range(EPOCHS):
                    model.train()
                    order = rng.permutation(training)
                    for start in range(0, len(order), 128):
                        index = order[start:start + 128]
                        loss = F.cross_entropy(model(tensor[index]), target[index])
                        if not torch.isfinite(loss):
                            raise RuntimeError(f'{tag} nonfinite loss at epoch{epoch + 1}')
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    model.eval()
                    with torch.no_grad():
                        output = model(tensor[validation])
                        validation_loss = float(F.cross_entropy(output, target[validation]))
                        validation_acc = float((output.argmax(1) == target[validation]).float().mean())
                    curve.append([epoch + 1, validation_loss, validation_acc])
                    if validation_loss < best_loss:
                        best_loss, best_epoch = validation_loss, epoch + 1
                        best_state = copy.deepcopy(model.state_dict())
                    if (epoch + 1) % 100 == 0:
                        print(tag, 'epoch', epoch + 1, 'best_val_loss', round(best_loss, 4), flush=True)
                model.load_state_dict(best_state)
                payload = {'subject': subject, 'seed': seed, 'arm': arm, 'weight': weights[arm], 'state': best_state}
                torch.save(payload, OUT / f'{tag}_bundle.pt')
                probability = probabilities(model, tensor[validation])
                np.save(OUT / f'{tag}_validation.npy', probability)
                orthogonality = max(float((parameter.T @ parameter - torch.eye(parameter.shape[1], device='cuda')).norm())
                                    for parameter in model.parameters() if isinstance(parameter, StiefelParameter))
                record = {'subject': subject, 'seed': seed, 'arm': arm, 'weight': weights[arm],
                          'val_loss': best_loss, 'val_acc': float((probability.argmax(1) == labels[validation]).mean()),
                          'best_epoch': best_epoch, 'seconds': time.time() - started,
                          'orthogonality_error': orthogonality, 'curve': curve}
                write_json(record_file, record)
                records[tag] = record
                print(tag, 'done', {key: value for key, value in record.items() if key != 'curve'}, flush=True)
    selection = {
        f'S{subject:02d}_{arm}': min([f'S{subject:02d}_{arm}_s{seed}' for seed in SEEDS],
                                   key=lambda tag: records[tag]['val_loss'])
        for subject in SUBJECTS for arm in ARMS}
    write_json(OUT / 'selection.json', selection)


def score(probability, labels, subjects):
    correct = probability.argmax(1) == labels
    return {'accuracy': float(correct.mean()), 'low4': float(correct[np.isin(subjects, sorted(LOW))].mean()),
            'high5': float(correct[~np.isin(subjects, sorted(LOW))].mean()),
            'per_subject': {f'S{subject:02d}': float(correct[subjects == subject].mean()) for subject in SUBJECTS}}


def evaluate():
    from scipy.io import loadmat
    selection = json.loads((OUT / 'selection.json').read_text(encoding='utf-8'))
    original_selection = json.loads((BASELINES / 'selection.json').read_text(encoding='utf-8'))
    assert len(selection) == 27
    predictions = {arm: {seed: [] for seed in SEEDS} for arm in ('original', *ARMS)}
    selected = {arm: [] for arm in predictions}
    best = {arm: {} for arm in predictions}
    labels_all = []
    for subject in SUBJECTS:
        source = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat')
        tensor = torch.tensor(source['x_test'][:, None, :, 124:562].astype(np.float32), device='cuda')
        labels = source['y_test'].reshape(-1).astype(np.int64)
        labels_all.append(labels)
        personal = {arm: [] for arm in predictions}
        for seed in SEEDS:
            original = np.load(BASELINES / f'S{subject:02d}_original_s{seed}_test.npz')['probability']
            current = {'original': original}
            for arm in ARMS:
                tag = f'S{subject:02d}_{arm}_s{seed}'
                model = load_model(OUT / f'{tag}_bundle.pt')
                current[arm] = probabilities(model, tensor)
                if tag == selection[f'S{subject:02d}_{arm}']:
                    selected[arm].append(current[arm])
            if f'S{subject:02d}_original_s{seed}' == original_selection[f'S{subject:02d}_original']:
                selected['original'].append(original)
            for arm, probability in current.items():
                predictions[arm][seed].append(probability)
                personal[arm].append(float((probability.argmax(1) == labels).mean()))
            np.savez(OUT / f'S{subject:02d}_s{seed}_test.npz', labels=labels, **current)
        for arm in predictions:
            best[arm][f'S{subject:02d}'] = max(personal[arm])
        print(f'S{subject:02d}', {arm: round(max(values) * 100, 2) for arm, values in personal.items()}, flush=True)
    labels = np.concatenate(labels_all)
    subjects = np.repeat(SUBJECTS, 288)
    result = {'scope': 'all9 exploratory per-subject MAtt covariance shrinkage', 'selection': selection,
              'same_seed': {}, 'validation_selected': {}, 'best_per_subject': {}}
    for arm in predictions:
        result['same_seed'][arm] = {}
        for seed in SEEDS:
            probability = np.concatenate(predictions[arm][seed])
            reference = np.concatenate(predictions['original'][seed])
            result['same_seed'][arm][str(seed)] = score(probability, labels, subjects)
            result['same_seed'][arm][str(seed)]['delta_pp'] = 100 * float((probability.argmax(1) == labels).mean()
                                                                       - (reference.argmax(1) == labels).mean())
        probability = np.concatenate(selected[arm])
        reference = np.concatenate(selected['original'])
        result['validation_selected'][arm] = score(probability, labels, subjects)
        result['validation_selected'][arm]['paired_vs_original'] = paired(reference, probability, labels)
        result['best_per_subject'][arm] = {
            'per_subject': best[arm], 'accuracy': float(np.mean(list(best[arm].values()))),
            'low4': float(np.mean([best[arm][f'S{subject:02d}'] for subject in sorted(LOW)])),
            'high5': float(np.mean([best[arm][f'S{subject:02d}'] for subject in SUBJECTS if subject not in LOW]))}
    reference = np.concatenate(selected['individual'])
    result['individual_vs_controls'] = {arm: paired(np.concatenate(selected[arm]), reference, labels)
                                        for arm in ('cohort_mean', 'donor')}
    write_json(OUT / 'individual_noise_shrink.json', result)
    print('validation_selected', {arm: {'accuracy': row['accuracy'], 'paired': row['paired_vs_original']}
                                  for arm, row in result['validation_selected'].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('measure', 'train', 'evaluate'), required=True)
    parser.add_argument('--seed', type=int, default=42, choices=(42,))
    arguments = parser.parse_args()
    torch.set_num_threads(4)
    use_batched(True)
    OUT.mkdir(parents=True, exist_ok=True)
    {'measure': measure, 'train': train, 'evaluate': evaluate}[arguments.stage]()


if __name__ == '__main__':
    main()
