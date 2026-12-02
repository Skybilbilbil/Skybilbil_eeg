"""在同配置的同一批试次上，用四分类模板连接传感器、冻结表示和真实分类头。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from analyze_four_class_feature_geometry import extract, fit_templates, OUT as GEOMETRY
from analyze_shared_pair_readout import BASE, digest, write_json
from audit_sensor_band_contrasts import BANDS, band_log_power, load_session, relative, spectra
from exp_mixopt_d12 import DATA, ROOT, STEP, SUBJ, WIN, build_matt_model, load_split

OUT = ROOT / 'MAtt_baseline/results/v24_class_readout_bridge'


def summarize(pred, y):
    ok = pred == y
    confusion = np.bincount((4 * y + pred).ravel(), minlength=16).reshape(4, 4)
    return {'correct': int(ok.sum()), 'accuracy': float(ok.mean()),
            'per_subject': dict(zip(SUBJ, ok.mean(1).tolist())), 'confusion': confusion.tolist()}


def margin(scores, y):
    true = np.take_along_axis(scores, y[..., None], axis=-1)[..., 0]
    masked = np.where(np.eye(4, dtype=bool)[y], -np.inf, scores)
    return true - masked.max(-1)


def unit_rms(d):
    n = np.sqrt(np.mean(np.sum(d ** 2, axis=-1), axis=-1))
    assert np.all(n > 0)
    return d / n[..., None, None]


def same_class_correlations(a, b, y):
    # 逐人、逐真实类排序后再合并，每人只贡献一个相关系数；不混入跨人或跨类均值差。
    per = {}
    for i, s in enumerate(SUBJ):
        av = np.concatenate([rankdata(a[i, y[i] == c]) - 36.5 for c in range(4)])
        bv = np.concatenate([rankdata(b[i, y[i] == c]) - 36.5 for c in range(4)])
        assert np.linalg.norm(av) > 0 and np.linalg.norm(bv) > 0
        per[s] = float(np.dot(av, bv) / (np.linalg.norm(av) * np.linalg.norm(bv)))
    return {'mean_rho': float(np.mean(list(per.values()))), 'per_subject': per}


def sensor(part, expected):
    parts = {name: [] for name, _, _ in BANDS}
    for i in range(1, 10):
        raw, labels = load_session(i, part)
        np.testing.assert_array_equal(labels, expected[i - 1])
        f, p = spectra(raw)
        for name, lo, hi in BANDS:
            parts[name].append(relative(band_log_power(f, p, lo, hi)))
    return {name: np.concatenate(values) for name, values in parts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=[42], required=True)
    seed = parser.parse_args().seed
    torch.set_num_threads(4)
    checkpoint = BASE / f'zero_point_s{seed}.pt'
    protocol, split, old_directions = BASE/'protocol.json', BASE/'split.npz', GEOMETRY/'T_directions.npz'
    frozen = BASE/'zero_point_predictions.npz'
    data = sorted(DATA.glob('BCIC_S0[1-9]_[TE].mat'))
    assert len(data) == 18
    sources = [checkpoint, protocol, split, old_directions, frozen, BASE/f'zero_point_s{seed}_val.npy',
               Path(__file__).resolve(), *data, *[Path(__file__).with_name(f + '.py') for f in
                    ('analyze_four_class_feature_geometry', 'analyze_shared_pair_readout',
                     'audit_sensor_band_contrasts', 'exp_mixopt_d12')],
               *[ROOT/p for p in ('preprocess/alignment.py', 'MAtt_baseline/mAtt/mAtt.py',
                                  'MAtt_baseline/mAtt/spd.py', 'MAtt_baseline/utils/functions.py')]]
    checks = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    model = build_matt_model(WIN, STEP, json.loads(protocol.read_text())['args']).to('cpu').eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.requires_grad_(False)
    with np.load(split) as idx:
        train, val = idx['train_index'], idx['val_index']
    assert (len(train), len(val)) == (2203, 389)
    np.testing.assert_array_equal(np.sort(np.r_[train, val]), np.arange(2592))
    sessions = load_split()
    ty = np.stack([z[1] for z in sessions])
    ey = np.stack([z[3] for z in sessions])
    assert all(np.array_equal(np.bincount(row), np.full(4, 72)) for row in ey)
    t, found_val = extract(model, [z[0] for z in sessions])
    np.testing.assert_allclose(found_val[val], np.load(BASE/f'zero_point_s{seed}_val.npy'), atol=1e-4, rtol=1e-4)
    t = sensor('T', ty) | t
    train_people = np.repeat(np.arange(9), 288)
    params = {}
    with np.load(old_directions) as old:
        for stage, x in t.items():
            own = fit_templates(x, ty.ravel(), train_people, train)[0]
            if stage + '_own' in old:
                np.testing.assert_allclose(own, old[stage+'_own'], atol=2e-6, rtol=1e-4)
            other = (own.sum(axis=0) - own) / 8
            center = np.stack([x[train[train_people[train] == i]].mean(0) for i in range(9)])
            params[stage] = (center, unit_rms(own), unit_rms(other), np.broadcast_to(unit_rms(own.mean(0)), own.shape))
    # 输出目录亦可由 shell 预建用于保留完整运行日志。
    OUT.mkdir(exist_ok=True)
    assert not any((OUT / name).exists() for name in ('T_parameters.npz', 'E_trial_scores.npz', 'results.json'))
    np.savez_compressed(OUT/'T_parameters.npz', train_indices=train, **{f'{s}_{a}': x
        for s, xs in params.items() for a,x in zip(('center','own','other8','pooled9'), xs)})
    print('T templates frozen; scoring the same E trial order.', flush=True)
    e, probabilities = extract(model, [z[2] for z in sessions])
    e = sensor('E', ey) | e
    with np.load(frozen) as old:
        np.testing.assert_array_equal(old['subject'], train_people)
        np.testing.assert_array_equal(old['y'], ey.ravel())
        np.testing.assert_allclose(probabilities, old['single'][0], atol=1e-4, rtol=1e-4)
        np.testing.assert_array_equal(probabilities.argmax(1), old['single'][0].argmax(1))
    probs = probabilities.reshape(9, 288, 4)
    head = probs.argmax(-1)
    head_margin = margin(np.log(probs), ey)
    out = {'seed': seed, 'train_counts': np.bincount(train_people[train]).tolist(), 'n_E': int(ey.size),
           'head': summarize(head, ey), 'stages': {}, 'adjacent': {}, 'source_sha256': checks,
           'scope': {'head': 'optimizer_projection zero_point frozen single shared model; not dual-branch fusion',
             'centering': 'all arms use own unlabeled mean of original T training fold per stage (same offset)',
             'readout': 'argmax of four linear dot products with RMS-normalized centered class means; no E statistics, no pair restricted by truth',
             'sensor': 'no extra EA, 124:562 fixed power topography, matched trial IDs; model stages from transductive EA',
             'relation': 'rank correlations within subject and true class on paired trials; association, not mediation or training-selected variables',
             'experimental_limit': 'used historically E, seen people, frozen model stages jointly transform inputs; no neural training'}}
    save = {'labels': ey, 'participant': train_people.reshape(9,288), 'trial_in_session': np.tile(np.arange(288), (9,1)),
            'head_probability': probs, 'head_margin': head_margin}
    for stage, z in e.items():
        cent, *directions = params[stage]
        centered = z.reshape(9, 288, -1) - cent[:, None, :]
        row = {}
        for name, d in zip(('own', 'other8', 'pooled9'), directions):
            score = centered @ np.swapaxes(d, -1, -2)
            m = margin(score, ey)
            pred = score.argmax(-1)
            row[name] = summarize(pred, ey) | {'margin_vs_head': same_class_correlations(m, head_margin, ey)}
            save[f'{stage}_{name}_score'] = score
            save[f'{stage}_{name}_margin'] = m
        a, b = save[f'{stage}_own_score'].argmax(-1) == ey, save[f'{stage}_other8_score'].argmax(-1) == ey
        row['own_vs_other8'] = {'gain': int((a & ~b).sum()), 'loss': int((~a & b).sum()),
                               'subjects_up': int((a.mean(1)>b.mean(1)).sum()),
                               'subjects_tied': int((a.mean(1)==b.mean(1)).sum())}
        out['stages'][stage] = row
    for a,b in (('mu','input'), ('beta','input'), ('input','e2r'), ('e2r','tangent')):
        out['adjacent'][a+'__'+b] = {name: same_class_correlations(save[f'{a}_{name}_margin'],
                                      save[f'{b}_{name}_margin'], ey) for name in ('own','other8')}
    assert all(digest(ROOT / p) == h for p,h in checks.items())
    np.savez_compressed(OUT/'E_trial_scores.npz', **save)
    write_json(OUT/'results.json', out)
    print('head', out['head']['accuracy'])
    for stage,row in out['stages'].items():
        print(stage, [(key, round(row[key]['accuracy'],5), round(row[key]['margin_vs_head']['mean_rho'],4))
                      for key in ('own','other8','pooled9')], row['own_vs_other8'])
    print('adjacent', {k: {x: round(y['mean_rho'],4) for x,y in v.items()} for k,v in out['adjacent'].items()})


if __name__ == '__main__':
    main()
