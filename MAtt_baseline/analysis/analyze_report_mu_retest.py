"""九人T训练到E的mu左右手差分拓扑重测，所有身份排列作匹配对照。"""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from exp_report_mu_prior import OUT, DATA, SUBJECTS, load_training, mu_features, write_json


def main():
    recipe = {
        'scope': 'exploratory after prior E analyses; measurement retest uses E labels, not model training',
        'training': 'original T training252, same T-estimated peaks; no T-validation trials',
        'feature': 'left mean log mu power minus right mean log mu power, 22 channels',
        'spatial': 'remove channel mean before cosine, then compare own T-to-E with all9! identity assignments',
        'bands': 'personal T-estimated peak +/-1.5Hz and fixed10Hz +/-1.5Hz',
        'test': 'one-sided exact assignment permutation, Holm over two frequency definitions',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write_json(OUT / 'mu_topology_retest_protocol.json', recipe)
    metadata = json.loads((OUT / 'measurement.json').read_text(encoding='utf-8'))
    profiles = {band: {'T': [], 'E': []} for band in ('personal', 'fixed10')}
    for subject in SUBJECTS:
        values, labels, training, _ = load_training(subject)
        source = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat')
        evaluation = source['x_test'][:, :, 124:562].astype(np.float32)
        evaluation_labels = source['y_test'].reshape(-1).astype(np.int64)
        for band in profiles:
            peak = metadata[f'S{subject:02d}']['alpha_peak_hz'] if band == 'personal' else 10.0
            for session, data, target in [('T', values[training], labels[training]),
                                           ('E', evaluation, evaluation_labels)]:
                features = mu_features(data, peak)
                difference = features[target == 0].mean(0) - features[target == 1].mean(0)
                profiles[band][session].append(difference)
    # 九人身份一一对应的全部9!排列，同一试次不作独立身份重复。
    assignments = np.array(list(itertools.permutations(range(9))), dtype=np.int16)
    result = {'protocol': recipe, 'bands': {}}
    arrays = {}
    for band, sessions in profiles.items():
        t, e = np.stack(sessions['T']), np.stack(sessions['E'])
        arrays[f'{band}_T'], arrays[f'{band}_E'] = t, e
        t = t - t.mean(1, keepdims=True)
        e = e - e.mean(1, keepdims=True)
        assert np.all(np.linalg.norm(t, axis=1) > 0) and np.all(np.linalg.norm(e, axis=1) > 0)
        # 方向余弦只比较拓扑，去掉整体幅度及通道共同功率变化。
        similarity = (t / np.linalg.norm(t, axis=1, keepdims=True)) @ (e / np.linalg.norm(e, axis=1, keepdims=True)).T
        matched = float(np.diag(similarity).mean())
        null = similarity[np.arange(9)[None], assignments].mean(1)
        off_diagonal = similarity[~np.eye(9, dtype=bool)]
        result['bands'][band] = {
            'similarity_T_rows_E_columns': similarity.tolist(),
            'own_cosine_per_subject': np.diag(similarity).tolist(),
            'mean_own_cosine': matched, 'mean_other_cosine': float(off_diagonal.mean()),
            'own_minus_other_cosine': matched - float(off_diagonal.mean()),
            'assignment_exact_one_sided_p': float((null >= matched - 1e-12).mean()),
            'assignments': len(assignments),
            'E_nearest_T_subject': (similarity.argmax(0) + 1).tolist(),
            'nearest_identity_correct': int((similarity.argmax(0) == np.arange(9)).sum()),
            'own_rank_among_T_profiles': (1 + (similarity > np.diag(similarity)[None] + 1e-12).sum(0)).tolist(),
        }
    adjusted = 0.0
    for rank, band in enumerate(sorted(result['bands'], key=lambda name: result['bands'][name]['assignment_exact_one_sided_p'])):
        adjusted = max(adjusted, min(1.0, (2 - rank) * result['bands'][band]['assignment_exact_one_sided_p']))
        result['bands'][band]['holm_p_over_two_bands'] = adjusted
    np.savez(OUT / 'mu_topology_retest_vectors.npz', **arrays)
    write_json(OUT / 'mu_topology_retest.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
