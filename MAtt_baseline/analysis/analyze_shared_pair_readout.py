"""固定共享 MAtt 特征，比较九人六个类别对的阈值、分类方向及标准化。"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from exp_mixopt_d12 import DATA, ROOT, SUBJ, WIN, STEP, LDA, build_matt_model, load_split


BASE = ROOT / 'MAtt_baseline/results/optimizer_projection'
OUT = ROOT / 'MAtt_baseline/results/shared_pair_readout'
PAIRS = tuple(itertools.combinations(range(4), 2))
CLASSES = ('left_hand', 'right_hand', 'feet', 'tongue')
ARMS = ('shared', 'personal_threshold', 'personal_lda', 'personal_scaled_lda')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


@torch.inference_mode()
def extract(model, blocks, device):
    features, probabilities = [], []
    for block in blocks:
        values = torch.tensor(block, dtype=torch.float32, device=device)
        for batch in values.split(128):
            feature = model._features(batch.unsqueeze(1))
            features.append(feature.cpu().numpy())
            probabilities.append(model.linear(feature).softmax(1).cpu().numpy())
    return np.concatenate(features).astype(np.float64), np.concatenate(probabilities)


def fit_pair(features, labels, pair, center, scale):
    x = (features - center) / scale
    lda = LDA(solver='lsqr', shrinkage='auto', priors=[.5, .5]).fit(x, labels)
    np.testing.assert_array_equal(lda.classes_, pair)
    np.testing.assert_allclose(x @ lda.coef_[0] + lda.intercept_[0], lda.decision_function(x), atol=1e-10)
    return lda.coef_[0], float(lda.intercept_[0])


def fit_readouts(features, labels, subjects, training):
    features, labels, subjects = features[training], labels[training], subjects[training]
    shared_center, shared_scale = features.mean(0), features.std(0) + 1e-6
    personal_scaling = [(features[subjects == i].mean(0), features[subjects == i].std(0) + 1e-6)
                        for i in range(9)]
    weights = np.empty((9, 6, 4, features.shape[1]))
    biases = np.empty((9, 6, 4))
    for pair_index, pair in enumerate(PAIRS):
        mask = np.isin(labels, pair)
        shared_direction, shared_bias = fit_pair(features[mask], labels[mask], pair, shared_center, shared_scale)
        for i, (own_center, own_scale) in enumerate(personal_scaling):
            selected = mask & (subjects == i)
            x, y = features[selected], labels[selected]
            assert min((y == c).sum() for c in pair) >= 2
            # 两类训练折投影均值的中点只改变截距，所有试次的排序保持。
            score = ((x - shared_center) / shared_scale) @ shared_direction
            threshold_bias = -.5 * (score[y == pair[0]].mean() + score[y == pair[1]].mean())
            own_direction, own_bias = fit_pair(x, y, pair, shared_center, shared_scale)
            scaled_direction, scaled_bias = fit_pair(x, y, pair, own_center, own_scale)
            for arm, (direction, bias, center, scale) in enumerate((
                (shared_direction, shared_bias, shared_center, shared_scale),
                (shared_direction, threshold_bias, shared_center, shared_scale),
                (own_direction, own_bias, shared_center, shared_scale),
                (scaled_direction, scaled_bias, own_center, own_scale),
            )):
                # 将标准化折合进权重，使同一原始特征空间的方向可直接比较。
                weights[i, pair_index, arm] = direction / scale
                biases[i, pair_index, arm] = bias - center @ (direction / scale)
    np.testing.assert_array_equal(weights[:, :, 0], weights[:, :, 1])
    np.testing.assert_array_equal(weights[:, :, 0], np.broadcast_to(weights[:1, :, 0], weights[:, :, 0].shape))
    assert np.isfinite(weights).all() and np.isfinite(biases).all()
    return weights, biases


def evaluate(features, labels, subjects, weights, biases):
    rows, score_blocks, label_blocks, index_blocks = [], [], [], []
    for i in range(9):
        for p, pair in enumerate(PAIRS):
            indices = np.flatnonzero((subjects == i) & np.isin(labels, pair))
            y = labels[indices] == pair[1]
            assert y.sum() == 72 and len(y) == 144
            scores = features[indices] @ weights[i, p].T + biases[i, p]
            predicted = scores > 0
            correct = predicted == y[:, None]
            mean0, mean1 = scores[~y].mean(0), scores[y].mean(0)
            spread = np.sqrt((scores[~y].var(0, ddof=1) + scores[y].var(0, ddof=1)) / 2)
            assert (spread > 0).all()
            separation = (mean1 - mean0) / spread
            aucs = [roc_auc_score(y, scores[:, a]) for a in range(4)]
            assert aucs[0] == aucs[1]
            np.testing.assert_allclose(separation[0], separation[1], atol=1e-12)
            row = {'subject': SUBJ[i], 'class_a': CLASSES[pair[0]], 'class_b': CLASSES[pair[1]],
                   'n_test_a': 72, 'n_test_b': 72,
                   'shared_E_midpoint_in_score_SD': float((mean0[0] + mean1[0]) / (2 * spread[0])),
                   'threshold_shift_in_shared_E_score_SD': float((biases[i, p, 0] - biases[i, p, 1]) / spread[0])}
            for a, arm in enumerate(ARMS):
                row[f'{arm}_balanced_accuracy'] = float(correct[:, a].mean())
                row[f'{arm}_auc'] = float(aucs[a])
                row[f'{arm}_signed_dprime'] = float(separation[a])
                row[f'{arm}_recall_a'] = float(correct[~y, a].mean())
                row[f'{arm}_recall_b'] = float(correct[y, a].mean())
                if a:
                    row[f'{arm}_delta_balanced_accuracy_pp'] = 100 * (
                        row[f'{arm}_balanced_accuracy'] - row['shared_balanced_accuracy'])
                    row[f'{arm}_delta_auc_pp'] = 100 * (aucs[a] - aucs[0])
                    row[f'{arm}_fixes_vs_shared'] = int((correct[:, a] & ~correct[:, 0]).sum())
                    row[f'{arm}_new_errors_vs_shared'] = int((~correct[:, a] & correct[:, 0]).sum())
            rows.append(row)
            score_blocks.append(scores)
            label_blocks.append(y)
            index_blocks.append(indices)
    np.savez_compressed(OUT / 'E_pair_scores.npz', scores=np.stack(score_blocks),
                        is_class_b=np.stack(label_blocks), indices=np.stack(index_blocks))
    with (OUT / 'E_pair_metrics.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def aggregate(rows):
    metrics = ('balanced_accuracy', 'auc', 'signed_dprime')
    subjects = {subject: {arm: {metric: float(np.mean([r[f'{arm}_{metric}'] for r in rows if r['subject'] == subject]))
                                for metric in metrics} for arm in ARMS} for subject in SUBJ}
    means = {arm: {metric: float(np.mean([v[arm][metric] for v in subjects.values()])) for metric in metrics} for arm in ARMS}
    comparisons = [
        ('threshold_accuracy', 'personal_threshold', 'shared', 'balanced_accuracy'),
        ('local_rule_accuracy', 'personal_lda', 'personal_threshold', 'balanced_accuracy'),
        ('local_direction_auc', 'personal_lda', 'shared', 'auc'),
        ('local_scaling_accuracy', 'personal_scaled_lda', 'personal_lda', 'balanced_accuracy'),
        ('local_scaling_auc', 'personal_scaled_lda', 'personal_lda', 'auc'),
        ('local_complete_accuracy', 'personal_scaled_lda', 'shared', 'balanced_accuracy'),
    ]
    signs = np.array(list(itertools.product((-1, 1), repeat=9)))
    tests = {}
    for name, left, right, metric in comparisons:
        delta = np.array([v[left][metric] - v[right][metric] for v in subjects.values()])
        p = float((np.abs(signs @ delta) >= abs(delta.sum()) - 1e-12).mean())
        tests[name] = {'delta_pp': 100 * float(delta.mean()), 'subject_delta_pp': (100 * delta).tolist(),
                       'subject_signflip_p': p}
    adjusted = 0.
    for rank, name in enumerate(sorted(tests, key=lambda key: tests[key]['subject_signflip_p'])):
        adjusted = max(adjusted, min(1., (len(tests) - rank) * tests[name]['subject_signflip_p']))
        tests[name]['holm_p'] = adjusted
    return {'macro_mean': means, 'per_subject_macro_mean': subjects, 'comparisons': tests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, choices=[42])
    seed = parser.parse_args().seed
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = BASE / f'zero_point_s{seed}.pt'
    source_protocol = json.loads((BASE / 'protocol.json').read_text())
    axes = np.load(BASE / 'split.npz')
    training, validation = axes['train_index'], axes['val_index']
    np.testing.assert_array_equal(np.sort(np.r_[training, validation]), np.arange(2592))
    assert (len(training), len(validation)) == (2203, 389)
    OUT.mkdir(parents=True, exist_ok=True)
    model = build_matt_model(WIN, STEP, source_protocol['args']).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.requires_grad_(False)
    files = [checkpoint, BASE / 'protocol.json', BASE / 'split.npz', BASE / f'zero_point_s{seed}_val.npy',
             BASE / 'zero_point_predictions.npz', Path(__file__), Path(__file__).with_name('exp_mixopt_d12.py'),
             ROOT / 'MAtt_baseline/mAtt/mAtt.py', ROOT / 'MAtt_baseline/utils/functions.py',
             ROOT / 'preprocess/alignment.py',
             *sorted(DATA.glob('BCIC_S0[1-9]_[TE].mat'))]
    protocol = {'seed': seed, 'device': str(device), 'threads': torch.get_num_threads(),
                'checkpoint': str(checkpoint.relative_to(ROOT)), 'network': 'frozen MAtt classifier-input feature',
                'data': 'official128Hz full562 with existing per-person transductive EA from unlabeled T+E signals',
                'records': 'each person × 6 binary class pairs; E has 72 trials of each evaluated class',
                'fit': 'original 2203-row T fit split only; shared and nine person-specific heads use shrinkage LDA with equal priors',
                'threshold': 'shared slopes retained; individual T-fit midpoint sets equal-prior threshold',
                'axes': 'global or personal mean/SD from T-fit of all four classes, applied before fitting LDA',
                'aggregate': 'equal-weight mean over six pairs then nine people; exact sign flips by person, Holm over six comparisons',
                'scope': 'single checkpoint retrospective diagnostic; E historically examined; no neural training or E-based choices',
                'sha256': {str(path.relative_to(ROOT)): digest(path) for path in files}}
    write_json(OUT / 'protocol.json', protocol)
    print('Frozen checkpoint', checkpoint.name, device, flush=True)
    people = load_split()
    subjects = np.repeat(np.arange(9), 288)
    train_y = np.concatenate([person[1] for person in people])
    train_features, train_prob = extract(model, [person[0] for person in people], device)
    assert train_features.shape == (2592, model.linear.weight.shape[1]), train_features.shape
    assert np.isfinite(train_features).all()
    val_cache = np.load(BASE / f'zero_point_s{seed}_val.npy')
    val_error = float(np.max(np.abs(train_prob[validation] - val_cache)))
    np.testing.assert_allclose(train_prob[validation], val_cache, atol=1e-4, rtol=1e-4)
    weights, biases = fit_readouts(train_features, train_y, subjects, training)
    parameter_file = OUT / 'T_readouts.npz'
    np.savez_compressed(parameter_file, weights=weights, biases=biases, arms=ARMS, pairs=PAIRS)
    write_json(OUT / 'T_readouts_sha256.json', {parameter_file.name: digest(parameter_file)})
    print('T readouts locked; saved T validation probability maximum replay error', val_error, flush=True)
    test_y = np.concatenate([person[3] for person in people])
    test_features, test_prob = extract(model, [person[2] for person in people], device)
    recorded = np.load(BASE / 'zero_point_predictions.npz')
    np.testing.assert_array_equal(test_y, recorded['y'])
    np.testing.assert_array_equal(subjects, recorded['subject'])
    original = recorded['single'][0]
    test_error = float(np.max(np.abs(test_prob - original)))
    np.testing.assert_allclose(test_prob, original, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(test_prob.argmax(1), original.argmax(1))
    assert np.isfinite(test_features).all()
    rows = evaluate(test_features, test_y, subjects, weights, biases)
    result = aggregate(rows)
    result['verification'] = {'rows': len(rows), 'feature_dimension': train_features.shape[1],
                              'original_E_accuracy': float((test_prob.argmax(1) == test_y).mean()),
                              'T_validation_max_replay_error': val_error, 'E_max_replay_error': test_error,
                              'threshold_only_rank_and_dprime_unchanged': True}
    assert len(rows) == 54
    for path, recorded_hash in protocol['sha256'].items():
        assert digest(ROOT / path) == recorded_hash, path
    write_json(OUT / 'summary.json', result)
    print(json.dumps(result['macro_mean'], indent=2), flush=True)


if __name__ == '__main__':
    main()
