"""九人共享：固定相同深度成员和同一经典拟合，在 T 内选权后评价 E。"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from audit_common_personal_closure import OUT, RES, changes, load_npz, predictions_metrics
from exp_mixopt_d12 import DATA, ROOT, bp, cov_tn, load_split, logvec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True, choices=[42])
    seed = parser.parse_args().seed
    path_a, path_b = (RES / name / f'pred_{seed}.npz' for name in ('mixopt_d12', 'mixopt_d18pred'))
    inputs = [path_a, path_b, *sorted(DATA.glob('BCIC_S0[1-9]_[TE].mat')),
              Path(__file__), Path(__file__).with_name('audit_common_personal_closure.py'),
              Path(__file__).with_name('exp_mixopt_d12.py'), ROOT / 'preprocess/alignment.py']
    assert len(inputs) == 24
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    hashes = {str(path.resolve().relative_to(ROOT)): sha(path) for path in inputs}
    a, b = load_npz(path_a), load_npz(path_b)
    per = load_split()
    raw_t = np.concatenate([p[0] for p in per]).astype(np.float32)
    y_t = np.concatenate([p[1] for p in per])
    order = np.random.default_rng(seed).permutation(len(raw_t))
    val, train = order[:388], order[388:]
    for data in (a, b):
        np.testing.assert_array_equal(data['yva'], y_t[val])
        np.testing.assert_array_equal(data['sb'], np.repeat(np.arange(9), 288))
    assert len(train) == 2204

    def features(x):
        return logvec(cov_tn(bp(x)[:, :, 124:562]))

    lt = features(raw_t)
    mean = lt[train].mean(0)
    scale = lt[train].std(0) + 1e-6
    model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    model.fit((lt[train] - mean) / scale, y_t[train])
    np.testing.assert_array_equal(model.classes_, np.arange(4))
    p_cv = model.predict_proba((lt[val] - mean) / scale)
    p_dv = (a['p_d_va'].astype(float) + b['p_d_va'].astype(float)) / 2
    # 沿用已有取权目标和网格；固定深度成员和经典系数，之后不重拟合。
    curve = {f'{w:.2f}': int(((w*p_dv + (1-w)*p_cv).argmax(1) == y_t[val]).sum())
             for w in np.linspace(0, 1, 21).round(2)}
    w = float(max(curve, key=curve.get))
    frozen = (model.coef_.copy(), model.intercept_.copy())
    raw_e = np.concatenate([p[2] for p in per]).astype(np.float32)
    y = np.concatenate([p[3] for p in per])
    for data in (a, b):
        np.testing.assert_array_equal(data['yte'], y)
    le = features(raw_e)
    p_c = model.predict_proba((le - mean) / scale)
    p_d = (a['p_deep'].astype(float) + b['p_deep'].astype(float)) / 2
    p_f = w*p_d + (1-w)*p_c
    for before, after in zip(frozen, (model.coef_, model.intercept_)):
        np.testing.assert_array_equal(before, after)
    e = predictions_metrics({'classic': p_c, 'deep': p_d, 'fused': p_f}, y)
    delta = {k: changes(p_f, p, y) for k, p in (('classic', p_c), ('deep', p_d))}
    signs = np.array(list(itertools.product((-1, 1), repeat=9)))
    for d in delta.values():
        counts = np.array(list(d['per_subject_net'].values()))
        d['n_subjects_up_down_tie'] = [int((counts > 0).sum()), int((counts < 0).sum()), int((counts == 0).sum())]
        d['subject_signflip_two_sided_p_exploratory'] = float((np.abs(signs @ counts) >= abs(counts.sum())).mean())
    result = {'seed': seed, 'n_T_fit': len(train), 'n_T_validation': len(val), 'n_E': len(y),
              'scope': 'Same two frozen seed42 deep members and the same one T-fit classic model on validation and E. All classic scaling and class fits use only 2204 T training trials. Subjectwise EA uses unlabeled T+E as in the existing project. No neural training, one classic fit; E was historically inspected and not independently held back for this comparison.',
              'source_sha256': hashes, 'validation_correct_count': curve, 'T_selected_deep_weight': w,
              'E': e, 'fused_vs_each': delta}
    assert all(sha(ROOT / p) == h for p, h in hashes.items())
    with (OUT / 'strict_fusion.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print('T validation:', w, curve[f'{w:.2f}'], '/', len(val))
    print('E correct counts:', {k: item['correct'] for k, item in e.items()})
    print('Fusion net gains vs classic and deep:', {k: (d['wins'], d['losses'], d['subject_signflip_two_sided_p_exploratory']) for k, d in delta.items()})


if __name__ == '__main__':
    main()
