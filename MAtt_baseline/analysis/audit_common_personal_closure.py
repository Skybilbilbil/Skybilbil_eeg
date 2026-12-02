"""复用冻结的四类方向、双分支概率及个人谱结果，不训练也不在 E 选参。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
OUT = RES / 'common_personal_closure'
STAGES = ('input', 'e2r', 'tangent')
CLASSES = ('left_hand', 'right_hand', 'feet', 'tongue')
SUBJECTS = [f'S{i:02d}' for i in range(1, 10)]


def rms(contrasts):
    return np.sqrt(np.square(contrasts).sum(axis=-1).mean(axis=-1))


def normalize(contrasts):
    scale = rms(contrasts)
    assert np.all(scale > 0)
    return contrasts / scale[..., None, None]


def other_people(own):
    # 仅排除模板中的目标本人，不排除冻结网络训练中见过该人。
    return (own.sum(axis=0) - own) / (len(own) - 1)


def alignment(a, b):
    return (normalize(a) * normalize(b)).sum(axis=-1).mean(axis=-1)


def projection_metrics(scores, labels, expected_signal):
    by_class = [scores[labels == c] for c in range(4)]
    assert all(len(block) == 72 for block in by_class)
    signal = np.mean([block[:, c].mean() - scores[:, c].mean()
                      for c, block in enumerate(by_class)])
    np.testing.assert_allclose(signal, expected_signal, atol=1e-10, rtol=1e-9)
    noise = np.sqrt(np.mean([block.var(axis=0, ddof=1) for block in by_class]))
    return float(signal / noise)


def geometry(t, e):
    output = {}
    for stage in STAGES:
        own, pooled = t[f'{stage}_own'], t[f'{stage}_pooled']
        test, scores = e[f'{stage}_contrasts'], e[f'{stage}_scores']
        labels = e['labels']
        assert own.shape == test.shape and scores.shape == (9, 2, 288, 4)
        np.testing.assert_allclose(own.mean(axis=0), pooled, atol=1e-12)
        np.testing.assert_allclose(normalize(own), t[f'{stage}_own_unit'], atol=1e-12)
        np.testing.assert_allclose(normalize(pooled), t[f'{stage}_pooled_unit'], atol=1e-12)
        other = other_people(own)
        # LOO 的投影可由已保存的九人、本人投影线性复算，重新归一化模板。
        other_scores = (9 * rms(pooled) * scores[:, 1] - rms(own)[:, None, None] * scores[:, 0])
        other_scores /= 8 * rms(other)[:, None, None]
        views = {'own': (own, scores[:, 0]), 'pooled9': (pooled, scores[:, 1]),
                 'other8': (other, other_scores)}
        rows = {s: {} for s in SUBJECTS}
        summaries = {}
        for name, (direction, projected) in views.items():
            align = alignment(direction, test)
            ratios = [projection_metrics(p, y, ref)
                      for p, y, ref in zip(projected, labels, align * rms(test))]
            summaries[name] = {'mean_cosine': float(align.mean()),
                               'subjects_positive_cosine': int((align > 0).sum()),
                               'mean_signal_over_noise': float(np.mean(ratios))}
            for s, c, value in zip(SUBJECTS, align, ratios):
                rows[s][name] = {'cosine': float(c), 'signal_over_noise': value}
        # 六个有向定义一致的类别差（后名减前名），保留符号；不把六对视作独立样本。
        pairs = {}
        for a in range(4):
            for b in range(a + 1, 4):
                row = {}
                for name, d in (('own', own), ('other8', other)):
                    d_t, d_e = d[:, b] - d[:, a], test[:, b] - test[:, a]
                    denom = np.linalg.norm(d_t, axis=1) * np.linalg.norm(d_e, axis=1)
                    assert np.all(denom > 0)
                    cosine = (d_t * d_e).sum(axis=1) / denom
                    row[name] = {'mean_cosine': float(cosine.mean()),
                                 'subjects_positive_cosine': int((cosine > 0).sum()),
                                 'per_subject': dict(zip(SUBJECTS, cosine.tolist()))}
                pairs[f'{CLASSES[a]}_vs_{CLASSES[b]}'] = row
        output[stage] = {'summary': summaries, 'per_subject': rows, 'pairs': pairs,
                         'own_over_other_signal_over_noise_n': sum(
                             r['own']['signal_over_noise'] > r['other8']['signal_over_noise']
                             for r in rows.values())}
    return output


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def predictions_metrics(predictions, y):
    assert y.shape == (2592,) and np.all((y >= 0) & (y < 4))
    assert np.all(np.array([np.bincount(b, minlength=4) for b in y.reshape(9, 288)]) == 72)
    methods = {}
    for name, p in predictions.items():
        assert p.shape == (len(y), 4) and np.isfinite(p).all() and np.all(p >= 0)
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
        pred = p.argmax(axis=1)
        correct = pred == y
        matrix = np.bincount(4 * y + pred, minlength=16).reshape(4, 4)
        assert np.trace(matrix) == correct.sum()
        methods[name] = {'accuracy': float(correct.mean()), 'correct': int(correct.sum()),
                         'per_subject_correct': dict(zip(SUBJECTS, correct.reshape(9, 288).sum(1).tolist())),
                         'confusion_true_by_pred': matrix.tolist()}
    return methods


def changes(test, ref, y):
    test, ref = test.argmax(axis=1), ref.argmax(axis=1)
    win, loss = (test == y) & (ref != y), (test != y) & (ref == y)
    net = win.astype(int) - loss
    assert (test == y).sum() - (ref == y).sum() == net.sum()
    wins = np.bincount(4 * y[win] + ref[win], minlength=16).reshape(4, 4)
    losses = np.bincount(4 * y[loss] + test[loss], minlength=16).reshape(4, 4)
    return {'wins': int(win.sum()), 'losses': int(loss.sum()), 'delta_pp': float(100 * net.mean()),
            'per_subject_net': dict(zip(SUBJECTS, net.reshape(9, 288).sum(1).tolist())),
            'old_error_corrected_true_by_old_prediction': wins.tolist(),
            'new_error_introduced_true_by_new_prediction': losses.tolist()}


def fusion_selection(a, b, stored):
    np.testing.assert_array_equal(a['yva'], b['yva'])
    np.testing.assert_allclose(a['p_c_va'], b['p_c_va'], atol=1e-9)
    assert a['yva'].shape == (388,)
    y = a['yva']
    deep = (a['p_d_va'] + b['p_d_va']) / 2
    curve = {f'{w:.2f}': float(((w * deep + (1 - w) * a['p_c_va']).argmax(1) == y).mean())
             for w in np.linspace(0, 1, 21).round(2)}
    assert curve == stored['val_curve']
    weight = float(max(curve, key=curve.get))
    assert weight == stored['w_selected_by_val']
    return {'deep_weight': weight, 'val_n': len(y), 'val_curve': curve}


def self_check():
    common = np.array([[1., 0], [-1, 0], [0, 1], [0, -1]])
    own = np.broadcast_to(common, (9, 4, 2)).copy()
    own[0] = -common
    np.testing.assert_allclose(other_people(own)[0], common)
    np.testing.assert_allclose(alignment(own, own), 1)
    np.testing.assert_allclose(alignment(other_people(own), own), [-1] + [1] * 8)
    # 缓存线性重组应与直接投影等价，涵盖方向与尺度不同的九人模板。
    rng = np.random.default_rng(42)
    own = rng.normal(size=(9, 4, 6))
    x = rng.normal(size=(9, 16, 6))
    pooled = own.mean(axis=0)
    binary = np.einsum('ntd,ncd->ntc', x, normalize(own))
    joint = x @ normalize(pooled).T
    reconstructed = (9*rms(pooled)*joint - rms(own)[:, None, None]*binary) / (8*rms(other_people(own))[:, None, None])
    direct = x @ normalize(other_people(own)).transpose(0, 2, 1)
    np.testing.assert_allclose(reconstructed, direct, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True, choices=[42])
    seed = parser.parse_args().seed
    self_check()
    prior = RES / 'four_class_feature_geometry'
    files = [prior/'T_directions.npz', prior/'E_projections.npz', prior/'summary.json',
             RES/f'mixopt_d12/pred_{seed}.npz', RES/f'mixopt_d18pred/pred_{seed}.npz',
             RES/'fusion_weight/fusion_weight.json', RES/'shared_fusion_spectrum/fused_predictions.npz']
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in [*files, Path(__file__).resolve()]}
    t, e, a, b, personal = [load_npz(files[i]) for i in (0, 1, 3, 4, 6)]
    features = geometry(t, e)
    original = json.loads(files[2].read_text())['stages']
    for stage, result in features.items():
        for new, old in [('own', 'own'), ('pooled9', 'pooled')]:
            np.testing.assert_allclose(result['summary'][new]['mean_cosine'], original[stage][f'{old}_T_to_E_alignment'])
            np.testing.assert_allclose(result['summary'][new]['mean_signal_over_noise'], original[stage][f'{old}_signal_over_noise'])

    choice = fusion_selection(a, b, json.loads(files[5].read_text()))
    y, sb = a['yte'], a['sb']
    for z in (b['yte'], personal['labels'], e['labels'].ravel()):
        np.testing.assert_array_equal(y, z)
    for z in (sb, b['sb']):
        np.testing.assert_array_equal(z, np.repeat(np.arange(9), 288))
    np.testing.assert_allclose(a['p_cls'], b['p_cls'], atol=1e-9)
    deep = (a['p_deep'].astype(float) + b['p_deep'].astype(float)) / 2
    classic = a['p_cls']
    w = choice['deep_weight']
    fusion = w * deep + (1 - w) * classic
    two_methods = {'classic': classic, 'deep': deep, 'fused': fusion}
    adapted = {k: personal[k] for k in ('baseline', 'personal', 'pooled', 'donor', 'flat')}
    np.testing.assert_allclose(adapted['flat'], adapted['baseline'], atol=1e-12)
    two_ok = (deep.argmax(1) == y, classic.argmax(1) == y)
    result = {'seed': seed, 'extra_network_training': 0, 'source_sha256': hashes, 'classes': CLASSES,
              'scope': {'geometry': 'Frozen seed42 shared model with subject-wise transductive EA. Other8 excludes the target only from T class-direction estimation, not EA or model training. E was historically reused; geometric summaries are descriptive.',
                        'fusion': 'Same seed42 d12/d18 networks on T validation and E; historical T accuracy rule and grid. Classic uses the T training fold for validation, and refits on full T before E, so not identical. No E-side selection here or independent E confirmation.',
                        'material': 'Full historical six-deep + classic fusion. Output-only re-audit of existing T-selected arms, no selection or refit; original T/E model-composition mismatch remains.'},
              'geometry': features,
              'two_branch_consistent_fusion': {'selection': choice, 'methods': predictions_metrics(two_methods, y),
                  'changes_vs_each_branch': {k: changes(fusion, p, y) for k, p in two_methods.items() if k != 'fused'},
                  'branch_correctness': {'both': int((two_ok[0] & two_ok[1]).sum()),
                                         'deep_only': int((two_ok[0] & ~two_ok[1]).sum()),
                                         'classic_only': int((~two_ok[0] & two_ok[1]).sum()),
                                         'neither': int((~two_ok[0] & ~two_ok[1]).sum())}},
              'full_fusion_material_error_audit': {'methods': predictions_metrics(adapted, y),
                  'each_arm_vs_base': {k: changes(p, adapted['baseline'], y) for k, p in adapted.items() if k != 'baseline'},
                  'personal_vs_control': {k: changes(adapted['personal'], adapted[k], y) for k in ('pooled', 'donor')}}}
    assert all(digest(ROOT / p) == expected for p, expected in hashes.items())
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'results.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    for stage, data in features.items():
        print(stage, data['summary'], 'own > other8', data['own_over_other_signal_over_noise_n'])
    for section in ('two_branch_consistent_fusion', 'full_fusion_material_error_audit'):
        print(section, {k: v['correct'] for k, v in result[section]['methods'].items()})
    print('Verified: cached labels, legacy geometry, T weight curve and source hashes; no training.')


if __name__ == '__main__':
    main()
