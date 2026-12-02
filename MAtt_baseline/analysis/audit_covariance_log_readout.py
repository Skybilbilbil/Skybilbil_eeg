"""完全相同的经典读出，比较迹归一化协方差直接展开和矩阵对数展开。"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from audit_common_personal_closure import RES, changes, predictions_metrics
from exp_mixopt_d12 import DATA, ROOT, bp, cov_tn, load_split, logvec


def svec(cov):
    row, col = np.triu_indices(cov.shape[-1])
    scale = np.where(row == col, 1, np.sqrt(2))
    return cov[:, row, col] * scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True, choices=[42])
    seed = parser.parse_args().seed
    strict_path = RES / 'common_personal_closure/strict_fusion.json'
    files = [strict_path, *sorted(DATA.glob('BCIC_S0[1-9]_[TE].mat')), Path(__file__),
             Path(__file__).with_name('exp_mixopt_d12.py'), ROOT / 'preprocess/alignment.py',
             Path(__file__).with_name('audit_common_personal_closure.py')]
    assert len(files) == 23
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    hashes = {str(p.resolve().relative_to(ROOT)): sha(p) for p in files}
    data = load_split()
    cov_t, y_t, cov_e, y_e = [np.concatenate([p[i] for p in data]) for i in range(4)]
    cov_t, cov_e = (cov_tn(bp(x.astype(np.float32))[:, :, 124:562]) for x in (cov_t, cov_e))
    np.testing.assert_allclose(np.trace(cov_t, axis1=1, axis2=2), 22, atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(svec(cov_t[:8]), axis=1),
                               np.linalg.norm(cov_t[:8], axis=(1, 2)), atol=1e-12)
    indices = np.random.default_rng(seed).permutation(len(y_t))
    val, fit = indices[:388], indices[388:]
    pred, val_acc = {}, {}
    for name, encoder in [('direct_cov', svec), ('log_cov', logvec)]:
        t = encoder(cov_t)
        mean, scale = t[fit].mean(0), t[fit].std(0) + 1e-6
        model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit((t[fit]-mean)/scale, y_t[fit])
        np.testing.assert_array_equal(model.classes_, np.arange(4))
        val_acc[name] = float((model.predict((t[val]-mean)/scale) == y_t[val]).mean())
        pred[name] = model.predict_proba((encoder(cov_e)-mean)/scale)
    metrics = predictions_metrics(pred, y_e)
    strict = json.loads(strict_path.read_text(encoding='utf-8'))
    assert metrics['log_cov'] == strict['E']['classic']
    delta = changes(pred['log_cov'], pred['direct_cov'], y_e)
    counts = np.array(list(delta['per_subject_net'].values()))
    flip = np.array(list(itertools.product((-1, 1), repeat=9)))
    delta['subject_signflip_two_sided_p_exploratory'] = float((np.abs(flip @ counts) >= abs(counts.sum())).mean())
    result = {'seed': seed, 'scope': 'Both use identical task windows, trace normalization, T-only fitted scaling/LDA, and subjectwise EA from unlabeled T+E. The direct and log coordinates are both isometric to their symmetric matrix Frobenius norms before standardizing. Comparison isolates the coordinate mapping in the classic readout, not general Riemannian methods vs Euclidean methods or a neural operator ablation. No E selection; E historically reused.',
              'n_T_fit': len(fit), 'n_T_validation': len(val), 'n_E': len(y_e), 'source_sha256': hashes,
              'validation_accuracy': val_acc, 'E': metrics, 'log_vs_direct': delta}
    assert all(sha(ROOT / p) == h for p, h in hashes.items())
    out = RES / 'covariance_log_readout'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'results.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    print('validation', val_acc, 'E', {k: v['accuracy'] for k, v in metrics.items()})
    print('log vs direct', delta['delta_pp'], 'pp', 'wins/losses', delta['wins'], delta['losses'],
          'subject signs', delta['subject_signflip_two_sided_p_exploratory'])


if __name__ == '__main__':
    main()
