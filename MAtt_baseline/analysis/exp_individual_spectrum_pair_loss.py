"""以既有M谱确定负类别对训练权重，逐人原版及权重错配同预算对照。

三臂均从原版各seed的T验证最佳权重开始，同样继续100轮。
分类架构与推理保持原版，训练损失的类别对权重是唯一实验因素。
"""
import argparse
import copy
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat
from scipy.stats import rankdata

from exp_individual_csp_init import (
    ROOT, DATA, OUT as BASELINES, SUBJECTS, SEEDS, StiefelParameter,
    MixOptimizer, load_training, make_model, probabilities, paired, use_batched, write_json,
)
from exp_individual_ratio_spectrum import PAIRS, measure

OUT = ROOT / 'MAtt_baseline/results/individual_spectrum_pair_loss'
ARMS = ('continued_ce', 'personal', 'permuted')
EPOCHS = 100
LOW = {2, 4, 5, 6}


def pair_weights(spectrum):
    log_spectrum = np.log(spectrum)
    shape = log_spectrum - log_spectrum.mean(1, keepdims=True)
    # 零均值高斯的Bhattacharyya分离度B=.5*sum(log cosh(loglambda/2))。
    separation = 0.5 * (np.logaddexp(shape / 2, -shape / 2) - np.log(2)).sum(1)
    assert separation.min() > 0
    weights = np.ones((4, 4))
    for (a, b), value in zip(PAIRS, separation):
        weights[a, b] = weights[b, a] = 1 / value
    for label in range(4):
        others = [c for c in range(4) if c != label]
        weights[label, others] *= 3 / weights[label, others].sum()
    permuted = weights.copy()
    for label in range(4):
        others = [c for c in range(4) if c != label]
        permuted[label, others] = np.roll(weights[label, others], 1)
        np.testing.assert_array_equal(np.sort(permuted[label, others]), np.sort(weights[label, others]))
    np.testing.assert_allclose(weights.sum(1), 4, atol=1e-12)
    return separation, weights, permuted


def weighted_loss(logits, labels, weights):
    # W_yy=1，其他3项均值为1。只重分配负类梯度，不增加全局损失系数。
    return F.cross_entropy(logits + torch.log(weights[labels]), labels)


def prepare():
    torch.manual_seed(42)
    logits = torch.randn(16, 4, device='cuda', requires_grad=True)
    labels = torch.arange(16, device='cuda') % 4
    reference = F.cross_entropy(logits, labels)
    uniform = weighted_loss(logits, labels, torch.ones(4, 4, device='cuda'))
    torch.testing.assert_close(reference, uniform, atol=0, rtol=0)
    g1 = torch.autograd.grad(reference, logits, retain_graph=True)[0]
    g2 = torch.autograd.grad(uniform, logits)[0]
    torch.testing.assert_close(g1, g2, atol=0, rtol=0)
    protocol = {
        'analysis_source': 'existing class covariance ratio spectrum, current Ttrain-only reestimate',
        'subjects': SUBJECTS, 'seeds': SEEDS, 'arms': ARMS,
        'data': 'official128Hz author438, no extraEA; Ttrain252/val36/E288',
        'weight': 'inverse Bhattacharyya separation from centered log M eigenvalues; per-row three negatives average1; target diagonal1',
        'loss': 'cross_entropy(logits + log(W[true_training_label]), true_training_label)',
        'controls': 'ordinary continuation CE and own row-wise negative-weight cyclic permutation',
        'initialization': 'same original T-best checkpoint per subject and seed for every arm',
        'budget': '100 continuation epochs per arm after same original training, bs128 including remainder124',
        'optimizer': 'original MixOptimizer(Adam), lr.0001, wd.1, state reset equally in all arms',
        'selection': 'minimum ordinary T-validation CE including starting checkpoint as epoch0',
        'seed_selection': 'use original T-validation-selected seed, same across arms',
        'inference': 'original MAtt architecture and forward, no pair weights or extra branch at test time',
        'primary_tests': 'personal vs ordinary continuation/permuted/original, nine-subject signflip Holm3',
        'scope': 'exploratory; historical E and earlier candidate E already viewed; new T choices before this E',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'dependency_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__).with_name('exp_individual_ratio_spectrum.py'),
                      Path(__file__).with_name('exp_individual_csp_init.py'),
                      *sorted((ROOT / 'reproduce/official_matt_src/mAtt').glob('*.py'))]},
        'uniform_loss_and_gradient_bitwise_equal': True,
    }
    write_json(OUT / 'protocol.json', protocol)
    selection = json.loads((BASELINES / 'selection.json').read_text())
    diagnostics, hashes = {}, {}
    for subject in SUBJECTS:
        x, y, training, validation = load_training(subject)
        _, _, spectrum, _ = measure(x, y, training)
        separation, weights, permuted = pair_weights(spectrum)
        np.savez(OUT / f'S{subject:02d}_weights.npz', spectrum=spectrum,
                 separation=separation, personal=weights, permuted=permuted,
                 continued_ce=np.ones((4, 4)), training=training, validation=validation)
        tag = selection[f'S{subject:02d}_original']
        probability = np.load(BASELINES / f'{tag}_validation.npy')
        labels = y[validation]
        error = []
        for a, b in PAIRS:
            mask = np.isin(labels, [a, b])
            prediction = np.where(probability[mask, a] > probability[mask, b], a, b)
            error.append(float((prediction != labels[mask]).mean()))
        diagnostics[f'S{subject:02d}'] = {'separation': separation.tolist(), 'pair_error': error,
                                        'weights': weights.tolist(), 'permuted': permuted.tolist()}
        for seed in SEEDS:
            for suffix in ('.pt', '_test.npz'):
                path = BASELINES / f'S{subject:02d}_original_s{seed}{suffix}'
                hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    ranked_separation = np.stack([rankdata(row['separation']) - 3.5 for row in diagnostics.values()])
    ranked_errors = np.stack([rankdata(row['pair_error']) - 3.5 for row in diagnostics.values()])
    rho = float((ranked_separation * ranked_errors).sum()
                / np.sqrt((ranked_separation ** 2).sum() * (ranked_errors ** 2).sum()))
    write_json(OUT / 'measurement.json', {'subjects': diagnostics, 'within_person_rank_correlation': rho,
               'diagnostic_scope': 'Tval-selected original models, T-validation pair errors, exploratory mechanism diagnostic'})
    write_json(OUT / 'baseline_sha256.json', hashes)
    print('All9 T measurements prepared, within-person rho', rho, flush=True)


def train():
    assert json.loads((OUT / 'protocol.json').read_text())['source_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    records = {}
    for subject in SUBJECTS:
        values, labels, training, validation = load_training(subject)
        measured = np.load(OUT / f'S{subject:02d}_weights.npz')
        tensor = torch.tensor(values[:, None], device='cuda')
        target = torch.tensor(labels, device='cuda')
        for seed in SEEDS:
            reference = torch.load(BASELINES / f'S{subject:02d}_original_s{seed}.pt', weights_only=True)
            for arm in ARMS:
                tag = f'S{subject:02d}_{arm}_s{seed}'
                path = OUT / f'{tag}_training.json'
                if path.exists():
                    records[tag] = json.loads(path.read_text())
                    continue
                started = time.time()
                model = make_model(seed)
                model.load_state_dict(reference)
                weights = torch.tensor(measured[arm], dtype=torch.float32, device='cuda')
                optimizer = MixOptimizer(torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=.1))
                model.eval()
                with torch.no_grad():
                    logits = model(tensor[validation])
                    best_loss = float(F.cross_entropy(logits, target[validation]))
                    accuracy = float((logits.argmax(1) == target[validation]).float().mean())
                best_epoch, best_state = 0, copy.deepcopy(model.state_dict())
                curve = [[0, best_loss, accuracy]]
                rng = np.random.default_rng(seed)
                for epoch in range(1, EPOCHS + 1):
                    model.train()
                    order = rng.permutation(training)
                    for start in range(0, len(order), 128):
                        index = order[start:start + 128]
                        loss = weighted_loss(model(tensor[index]), target[index], weights)
                        if not torch.isfinite(loss):
                            raise RuntimeError(f'{tag} nonfinite loss epoch{epoch}')
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    model.eval()
                    with torch.no_grad():
                        logits = model(tensor[validation])
                        loss_value = float(F.cross_entropy(logits, target[validation]))
                        accuracy = float((logits.argmax(1) == target[validation]).float().mean())
                    curve.append([epoch, loss_value, accuracy])
                    if loss_value < best_loss:
                        best_loss, best_epoch, best_state = loss_value, epoch, copy.deepcopy(model.state_dict())
                model.load_state_dict(best_state)
                torch.save(best_state, OUT / f'{tag}.pt')
                np.save(OUT / f'{tag}_validation.npy', probabilities(model, tensor[validation]))
                orthogonality = max(float((p.T @ p - torch.eye(p.shape[1], device='cuda')).norm())
                                    for p in model.parameters() if isinstance(p, StiefelParameter))
                record = {'subject': subject, 'seed': seed, 'arm': arm, 'best_epoch': best_epoch,
                          'val_loss': best_loss, 'seconds': time.time() - started,
                          'orthogonality_error': orthogonality, 'curve': curve}
                write_json(path, record)
                records[tag] = record
                print(tag, 'complete', 'best_epoch', best_epoch, 'val_CE', best_loss, flush=True)
    write_json(OUT / 'selection.json', {tag: {'best_epoch': row['best_epoch'], 'T_val_loss': row['val_loss']}
               for tag, row in records.items()})
    write_json(OUT / 'training_complete.json', {'fits': len(records),
               'seconds': sum(row['seconds'] for row in records.values()),
               'max_stiefel_error': max(row['orthogonality_error'] for row in records.values())})


def summary(probability, labels, identities):
    correct = probability.argmax(1) == labels
    low = np.isin(identities, tuple(LOW))
    return {'accuracy': float(correct.mean()), 'low4': float(correct[low].mean()),
            'high5': float(correct[~low].mean()),
            'per_subject': {f'S{s:02d}': float(correct[identities == s].mean()) for s in SUBJECTS}}


def evaluate():
    assert json.loads((OUT / 'training_complete.json').read_text())['fits'] == 81
    assert json.loads((OUT / 'protocol.json').read_text())['source_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    original_selection = json.loads((BASELINES / 'selection.json').read_text())
    arms = ('original', *ARMS)
    selected = {arm: [] for arm in arms}
    by_seed = {seed: {arm: [] for arm in arms} for seed in SEEDS}
    labels_all = []
    for subject in SUBJECTS:
        source = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat')
        values = torch.tensor(source['x_test'][:, None, :, 124:562].astype(np.float32), device='cuda')
        labels = source['y_test'].reshape(-1).astype(np.int64)
        labels_all.append(labels)
        output = {'labels': labels}
        for seed in SEEDS:
            original = np.load(BASELINES / f'S{subject:02d}_original_s{seed}_test.npz')['probability']
            predictions = {'original': original}
            for arm in ARMS:
                model = make_model(seed)
                model.load_state_dict(torch.load(OUT / f'S{subject:02d}_{arm}_s{seed}.pt', weights_only=True))
                predictions[arm] = probabilities(model, values)
            for arm, probability in predictions.items():
                assert np.isfinite(probability).all()
                np.testing.assert_allclose(probability.sum(1), 1, atol=1e-6)
                output[f'{arm}_s{seed}'] = probability
                by_seed[seed][arm].append(probability)
                if original_selection[f'S{subject:02d}_original'].endswith(f'_s{seed}'):
                    selected[arm].append(probability)
        np.savez(OUT / f'S{subject:02d}_predictions.npz', **output)
    labels, identities = np.concatenate(labels_all), np.repeat(SUBJECTS, 288)
    probabilities_all = {arm: np.concatenate(p) for arm, p in selected.items()}
    result = {'scope': 'same original T-selected seed, equal100epoch continuation, exploratory E',
              'validation_selected': {arm: summary(p, labels, identities) for arm, p in probabilities_all.items()},
              'same_seed': {}, 'descriptive_best3': {}, 'primary_tests': {}}
    for seed, rows in by_seed.items():
        result['same_seed'][str(seed)] = {arm: summary(np.concatenate(p), labels, identities) for arm, p in rows.items()}
    for arm in arms:
        per = {f'S{s:02d}': max(result['same_seed'][str(seed)][arm]['per_subject'][f'S{s:02d}'] for seed in SEEDS) for s in SUBJECTS}
        result['descriptive_best3'][arm] = {'accuracy': float(np.mean(list(per.values()))), 'per_subject': per}
    signs = np.array(list(itertools.product((-1, 1), repeat=9)))
    for control in ('original', 'continued_ce', 'permuted'):
        row_a = result['validation_selected']['personal']['per_subject']
        row_b = result['validation_selected'][control]['per_subject']
        difference = np.array([row_a[f'S{s:02d}'] - row_b[f'S{s:02d}'] for s in SUBJECTS])
        null = (signs * difference).mean(1)
        result['primary_tests'][control] = {**paired(probabilities_all[control], probabilities_all['personal'], labels),
            'subject_signflip_p': float((np.abs(null) >= abs(difference.mean()) - 1e-12).mean())}
    adjusted = 0
    for rank, control in enumerate(sorted(result['primary_tests'], key=lambda k: result['primary_tests'][k]['subject_signflip_p'])):
        row = result['primary_tests'][control]
        adjusted = max(adjusted, (3 - rank) * row['subject_signflip_p'])
        row['subject_holm3_p'] = min(1., adjusted)
    write_json(OUT / 'spectrum_pair_loss.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('prepare', 'train', 'evaluate'), required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    assert args.seed == 42
    torch.set_num_threads(1)
    use_batched(True)
    OUT.mkdir(parents=True, exist_ok=True)
    {'prepare': prepare, 'train': train, 'evaluate': evaluate}[args.stage]()
