# -*- coding: utf-8 -*-
"""共同验证折上选择谱正则化模型族，测试经典支沿用全T重拟合结果。"""
import json
from pathlib import Path

import numpy as np

from exp_mixopt_d12 import ROOT, sc

RESULTS = ROOT / 'MAtt_baseline' / 'results'
OUT = RESULTS / 'covariance_family'
SEEDS = (42, 2024, 7)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = RESULTS / 'optimizer_projection'
    shrink = RESULTS / 'covariance_shrinkage'
    split = np.load(base / 'split.npz')
    # 经典验证概率由同折训练得到，原两臂的相同数据公式可直接复用。
    from exp_mixopt_d12 import load_split, bp, cov_tn, logvec, LDA
    per = load_split()
    x = np.concatenate([row[0] for row in per]).astype(np.float32)
    y = np.concatenate([row[1] for row in per])
    feature = logvec(cov_tn(bp(x)[:, :, 124:562]))
    train_index, val_index = split['train_index'], split['val_index']
    mean, scale = feature[train_index].mean(0), feature[train_index].std(0) + 1e-6
    classifier = LDA(solver='lsqr', shrinkage='auto').fit(
        (feature[train_index] - mean) / scale, y[train_index],
    )
    classic_val = classifier.predict_proba((feature[val_index] - mean) / scale)
    val_families = {
        'original': [np.load(base / f'zero_point_s{s}_val.npy') for s in SEEDS],
        'fixed': [np.load(shrink / f'fixed_s{s}_val.npy') for s in SEEDS],
        'learned': [np.load(shrink / f'learned_s{s}_val.npy') for s in SEEDS],
    }
    sets = {'original3': ['original'], 'fixed3': ['fixed'], 'learned3': ['learned'],
            'original_fixed6': ['original', 'fixed'],
            'original_learned6': ['original', 'learned'],
            'all9': ['original', 'fixed', 'learned']}
    selection = {'sets': {}}
    for name, families in sets.items():
        probability = np.mean([p for family in families for p in val_families[family]], axis=0)
        curve = {str(round(float(w), 2)): float(((w * probability + (1 - w) * classic_val).argmax(1)
                                               == y[val_index]).mean()) for w in np.arange(0, 1.001, .05)}
        weight = max(curve, key=curve.get)
        selection['sets'][name] = {'families': families, 'weight': float(weight), 'val': curve[weight]}
    selection['selected'] = max(selection['sets'], key=lambda key: selection['sets'][key]['val'])
    selection['classic_test_fit'] = 'full T, same as historical 64.93 recipe'
    selection['scope'] = 'exploratory extension on previously inspected E'
    (OUT / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')

    test_families = {
        'original': np.load(base / 'zero_point_predictions.npz')['single'],
        'fixed': np.load(shrink / 'fixed_predictions.npz')['single'],
        'learned': np.load(shrink / 'learned_predictions.npz')['single'],
    }
    classic = np.load(RESULTS / 'mixopt_d12' / 'pred_42.npz')
    reference = np.load(base / 'zero_point_predictions.npz')
    assert np.array_equal(reference['y'], classic['yte'])
    results = {}
    for name, specification in selection['sets'].items():
        probability = np.mean(np.concatenate([test_families[key] for key in specification['families']]), axis=0)
        weight = specification['weight']
        fused = weight * probability + (1 - weight) * classic['p_cls']
        results[name] = {'family': sc(probability.argmax(1) == classic['yte'], classic['sb']),
                         'fused': sc(fused.argmax(1) == classic['yte'], classic['sb']),
                         **specification}
        np.savez(OUT / f'{name}_predictions.npz', family=probability, fused=fused,
                 y=classic['yte'], subject=classic['sb'])
    (OUT / 'covariance_family.json').write_text(json.dumps({'selection': selection, 'results': results}, indent=2), encoding='utf-8')
    print(json.dumps({'selected': selection['selected'], 'results': results}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
