"""九人四类 T→E：定位 MAtt 各阶段可由本人或九人共用的类别差异。"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from analyze_shared_pair_readout import BASE, digest, write_json
from exp_mixopt_d12 import DATA, ROOT, STEP, SUBJ, WIN, build_matt_model, load_split, logvec


OUT = ROOT / 'MAtt_baseline/results/four_class_feature_geometry'
STAGES = {'input': 253, 'e2r': 840, 'tangent': 312}
CLASSES = ('left_hand', 'right_hand', 'feet', 'tongue')


@torch.inference_mode()
def extract(model, blocks):
    stages = {key: [] for key in STAGES}
    probabilities = []

    def record_e2r(_module, _inputs, covariances):
        batch, windows, size, _ = covariances.shape
        matrices = covariances.reshape(-1, size, size).cpu().numpy()
        stages['e2r'].append(logvec(matrices).reshape(batch, windows * (size * (size + 1) // 2)))

    columns = model.tangent.vec
    multiplicity = np.where(columns.row_idx.cpu().numpy() != columns.col_idx.cpu().numpy(),
                            np.sqrt(2), 1.)
    hook = model.ract1.register_forward_hook(record_e2r)
    try:
        for block in blocks:
            for x in torch.as_tensor(block, dtype=torch.float32).split(128):
                x = x.unsqueeze(1)
                stages['input'].append(model._raw_cov_vec(x).cpu().numpy())
                features = model.get_features(x)
                probabilities.append(model.linear(features).softmax(1).cpu().numpy())
                # 上三角的非对角项乘 sqrt(2)，使内积与对称矩阵的 Frobenius 内积一致。
                weighted = features.cpu().numpy().reshape(len(x), -1, len(multiplicity)) * multiplicity
                stages['tangent'].append(weighted.reshape(len(x), -1))
    finally:
        hook.remove()
    all_features = {stage: np.concatenate(parts).astype(np.float64) for stage, parts in stages.items()}
    for stage, values in all_features.items():
        assert values.shape == (len(blocks) * 288, STAGES[stage]) and np.isfinite(values).all()
    return all_features, np.concatenate(probabilities)


def class_contrasts(values, labels):
    centers = np.stack([values[labels == c].mean(0) for c in range(4)])
    return centers - centers.mean(0)


def contrast_size(contrasts):
    return np.sqrt(np.mean(np.sum(contrasts ** 2, axis=-1), axis=-1))


def fit_templates(features, labels, people, train):
    contrasts = []
    for i in range(9):
        indices = train[people[train] == i]
        assert np.all(np.bincount(labels[indices], minlength=4) > 1)
        contrasts.append(class_contrasts(features[indices], labels[indices]))
    own = np.stack(contrasts)
    pooled = own.mean(0)
    personal_size, pooled_size = contrast_size(own), contrast_size(pooled)
    assert np.all(personal_size > 0) and pooled_size > 0
    return own, pooled, own / personal_size[:, None, None], pooled / pooled_size


def evaluate_stage(stage, features, labels, own, pooled, own_unit, pooled_unit):
    features, labels = features.reshape(9, 288, -1), labels.reshape(9, 288)
    rows, class_rows, test_contrasts, all_scores = [], [], [], []
    for i, subject in enumerate(SUBJ):
        x, y = features[i], labels[i]
        assert np.array_equal(np.bincount(y), np.full(4, 72))
        contrast = class_contrasts(x, y)
        contrast_rms = float(contrast_size(contrast))
        assert contrast_rms > 0
        directions = np.stack([own_unit[i], pooled_unit])
        # 在统一尺度的训练日方向上，量测试日同名类别的信号与类内波动。
        scores = (x - x.mean(0)) @ directions.transpose(0, 2, 1)
        class_signal = np.sum(directions * contrast, axis=-1)
        signal = class_signal.mean(axis=1)
        noise = np.sqrt(np.mean([scores[:, y == c, :].var(axis=1, ddof=1)
                                 for c in range(4)], axis=(0, 2)))
        assert np.all(noise > 0)
        alignment = signal / contrast_rms
        separation = signal / noise
        rows.append({
            'stage': stage, 'subject': subject, 'feature_dim': x.shape[-1], 'n_E': len(y),
            'E_contrast_rms': contrast_rms,
            'T_pooled_to_own_magnitude': float(contrast_size(pooled) / contrast_size(own[i])),
            'own_T_to_E_alignment': float(alignment[0]), 'pooled_T_to_E_alignment': float(alignment[1]),
            'alignment_gap': float(alignment[0] - alignment[1]),
            'own_projected_signal': float(signal[0]), 'pooled_projected_signal': float(signal[1]),
            'own_projected_within_SD': float(noise[0]), 'pooled_projected_within_SD': float(noise[1]),
            'own_signal_over_noise': float(separation[0]), 'pooled_signal_over_noise': float(separation[1]),
            'signal_over_noise_gap': float(separation[0] - separation[1]),
        })
        for c, name in enumerate(CLASSES):
            class_rows.append({'stage': stage, 'subject': subject, 'class': name,
                               'own_projected_contrast': float(class_signal[0, c]),
                               'pooled_projected_contrast': float(class_signal[1, c])})
        test_contrasts.append(contrast)
        all_scores.append(scores)
    return rows, class_rows, np.stack(test_contrasts), np.stack(all_scores)


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, choices=[42])
    seed = parser.parse_args().seed
    start = time.perf_counter()
    torch.set_num_threads(4)
    checkpoint = BASE / f'zero_point_s{seed}.pt'
    val_cache = BASE / f'zero_point_s{seed}_val.npy'
    test_cache = BASE / 'zero_point_predictions.npz'
    source_protocol = BASE / 'protocol.json'
    split = BASE / 'split.npz'
    data_files = sorted(DATA.glob('BCIC_S0[1-9]_[TE].mat'))
    assert len(data_files) == 18
    sources = ('MAtt_baseline/analysis/exp_mixopt_d12.py',
               'MAtt_baseline/analysis/analyze_shared_pair_readout.py',
               'MAtt_baseline/mAtt/mAtt.py', 'MAtt_baseline/mAtt/spd.py',
               'MAtt_baseline/utils/functions.py', 'preprocess/alignment.py')
    files = [checkpoint, val_cache, test_cache, source_protocol, split, *data_files,
             Path(__file__).resolve(), *(ROOT / path for path in sources)]
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        'seed': seed, 'checkpoint': str(checkpoint.relative_to(ROOT)), 'device': 'cpu, 4 threads',
        'data': 'official full562 at 128 Hz, existing subject-wise EA from unlabeled T+E inputs',
        'fit': 'original 2203 T training indices; 9 subjects, 4 class means centered within each subject',
        'shared': 'equal mean of nine centered T class contrasts, including the target subject',
        'scale': 'each set of four T contrasts normalized to RMS vector length one',
        'stages': {'input': 'existing _raw_cov_vec, task samples 192:562 after EA',
                   'e2r': 'before SPDNorm, log of four 20x20 covariances in isometric coordinates',
                   'tangent': 'same features as existing head input, reweighted in isometric coordinates for geometry'},
        'geometry': 'E centered class contrasts projected on T directions; cosine and signal/projected within-class SD',
        'records': 'all 2,592 E trials across nine people and all four classes; no classifier fit or neural training',
        'scope': 'single checkpoint; E previously inspected; different features stages change several operators together',
        'sha256': {str(path.relative_to(ROOT)): digest(path) for path in files},
    }
    write_json(OUT / 'protocol.json', protocol)

    axes = np.load(split)
    train, val = axes['train_index'], axes['val_index']
    assert (len(train), len(val)) == (2203, 389)
    np.testing.assert_array_equal(np.sort(np.r_[train, val]), np.arange(2592))
    build_args = json.loads(source_protocol.read_text())['args']
    model = build_matt_model(WIN, STEP, build_args).eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.requires_grad_(False)
    people = np.repeat(np.arange(9), 288)
    sessions = load_split()
    train_y = np.concatenate([person[1] for person in sessions])
    print('Extracting T features from frozen checkpoint', checkpoint.name, flush=True)
    train_features, train_prob = extract(model, [person[0] for person in sessions])
    saved_val = np.load(val_cache)
    np.testing.assert_allclose(train_prob[val], saved_val, atol=1e-4, rtol=1e-4)
    templates = {stage: fit_templates(values, train_y, people, train)
                 for stage, values in train_features.items()}
    t_reference = OUT / 'T_directions.npz'
    direction_keys = ('own', 'pooled', 'own_unit', 'pooled_unit')
    np.savez_compressed(t_reference, **{f'{stage}_{name}': value
                        for stage, values in templates.items()
                        for name, value in zip(direction_keys, values)})
    protocol['T_directions_sha256'] = digest(t_reference)
    write_json(OUT / 'protocol.json', protocol)
    print('T directions saved. Extracting E features.', flush=True)

    test_features, test_prob = extract(model, [person[2] for person in sessions])
    test_y = np.concatenate([person[3] for person in sessions])
    original = np.load(test_cache)
    np.testing.assert_array_equal(original['subject'], people)
    np.testing.assert_array_equal(original['y'], test_y)
    np.testing.assert_allclose(test_prob, original['single'][0], atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(test_prob.argmax(1), original['single'][0].argmax(1))
    result = {'stages': {}, 'replay': {
        'T_validation_max_probability_difference': float(np.max(np.abs(train_prob[val] - saved_val))),
        'E_max_probability_difference': float(np.max(np.abs(test_prob - original['single'][0]))),
        'E_original_predictions_identical': True}}
    all_rows, all_classes, diagnostics = [], [], {'labels': test_y.reshape(9, 288)}
    for stage, values in test_features.items():
        rows, class_rows, contrasts, scores = evaluate_stage(stage, values, test_y, *templates[stage])
        all_rows.extend(rows)
        all_classes.extend(class_rows)
        diagnostics[f'{stage}_contrasts'] = contrasts
        diagnostics[f'{stage}_scores'] = scores
        own, pooled = templates[stage][:2]
        metrics = ('own_T_to_E_alignment', 'pooled_T_to_E_alignment', 'alignment_gap',
                   'own_signal_over_noise', 'pooled_signal_over_noise', 'signal_over_noise_gap')
        result['stages'][stage] = {
            **{metric: float(np.mean([row[metric] for row in rows])) for metric in metrics},
            'T_shared_to_mean_personal_contrast_size': float(contrast_size(pooled) / contrast_size(own).mean()),
            'n_people_with_larger_own_alignment': sum(row['alignment_gap'] > 0 for row in rows),
            'n_people_with_larger_own_signal_over_noise': sum(row['signal_over_noise_gap'] > 0 for row in rows),
        }
    assert len(all_rows) == 27 and len(all_classes) == 108
    write_rows(OUT / 'per_subject_stage.csv', all_rows)
    write_rows(OUT / 'per_class_contrasts.csv', all_classes)
    np.savez_compressed(OUT / 'E_projections.npz', **diagnostics)
    for path, expected in protocol['sha256'].items():
        assert digest(ROOT / path) == expected, path
    assert digest(t_reference) == protocol['T_directions_sha256']
    result['elapsed_s'] = time.perf_counter() - start
    write_json(OUT / 'summary.json', result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
