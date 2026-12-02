"""被试内MAtt与共享融合(+个人M谱校正)的概率融合，单seed42，融合权重在T内合法选择。

问题：被试内模型的验证折(36条)已被共享模型训练过，无法与共享模型共用一个干净的验证折。
做法：被试内MAtt改用共享模型的seed42验证折(388条，每人37至49条)作验证，只在T的其余试次
(239至251条)上训练；于是两条线在这388条上都未训练，可联合选择融合权重。
被试内：官方128Hz、作者438点[124:562]、无额外EA、原版MAtt、350轮、MixOptimizer、lr5e-4、wd.1、bs128，seed42，
        按该折验证CE选轮次（与既有逐人配置一致，只是验证折换成共享的388条）。
共享  ：mixopt_d12 / mixopt_d18pred 的六支深度 + 经典，7:3；个人谱校正沿用 shared_fusion_spectrum 的冻结增益。
权重  ：全局单个w_within，网格0..1步长.1，按388条验证折CE选，平局取较小，先落盘后读E。
已知偏差：验证时的共享侧只有seed42两支(d12,d18)，E时用六支；个人谱增益已在同一折上选过。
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
from scipy.stats import binomtest

from exp_individual_csp_init import make_model, use_batched, write_json, probabilities, MixOptimizer

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'MAtt_baseline/results'
DATA = ROOT / 'saved_data/matt_official_data/data/BCICIV_2a_mat'
SHARED = RES / 'shared_fusion_spectrum'
OUT = RES / 'within_shared_crossfit_fusion'
SUBJECTS = tuple(range(1, 10))
EPOCHS, SEED = 350, 42
GRID = tuple(round(.1 * i, 1) for i in range(11))
W_SHARED = .70
LOW = np.array([s in (2, 4, 5, 6) for s in SUBJECTS])
NPZ = [RES / 'mixopt_d12' / f'pred_{s}.npz' for s in (42, 2024, 7)] + \
      [RES / 'mixopt_d18pred' / f'pred_{s}.npz' for s in (42, 2024, 7)]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(subject, part):
    key = {'T': ('x_train', 'y_train'), 'E': ('x_test', 'y_test')}[part]
    data = loadmat(DATA / f'BCIC_S{subject:02d}_{part}.mat', variable_names=list(key))
    return data[key[0]][:, :, 124:562].astype(np.float32), data[key[1]].reshape(-1).astype(np.int64)


def loss(p, y):
    return float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-15)).mean())


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'training_complete.json').exists(), '训练已完成'
    use_batched(True)
    records = {}
    for s in SUBJECTS:
        measurement = np.load(SHARED / f'S{s:02d}_measurement.npz')
        validation, training = measurement['validation'], measurement['training']
        values, labels = load(s, 'T')
        assert len(set(validation) & set(training)) == 0 and len(validation) + len(training) == 288
        tensor = torch.tensor(values[:, None], device='cuda')
        target = torch.tensor(labels, device='cuda')
        started = time.time()
        model = make_model(SEED)
        optimizer = MixOptimizer(torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=0.1))
        rng = np.random.default_rng(SEED)
        best_loss, best_state, best_epoch = float('inf'), None, None
        for epoch in range(EPOCHS):
            model.train()
            order = rng.permutation(training)
            for start in range(0, len(order), 128):
                index = order[start:start + 128]
                batch_loss = F.cross_entropy(model(tensor[index]), target[index])
                assert torch.isfinite(batch_loss)
                optimizer.zero_grad(); batch_loss.backward(); optimizer.step()
            model.eval()
            with torch.no_grad():
                validation_loss = float(F.cross_entropy(model(tensor[validation]), target[validation]))
            if validation_loss < best_loss:
                best_loss, best_epoch, best_state = validation_loss, epoch + 1, copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        torch.save(best_state, OUT / f'S{s:02d}_within_s{SEED}.pt')
        probability = probabilities(model, tensor[validation])
        np.save(OUT / f'S{s:02d}_within_val.npy', probability)
        records[f'S{s:02d}'] = {'best_epoch': best_epoch, 'val_ce': best_loss, 'n_train': int(len(training)),
                                'n_val': int(len(validation)), 'val_acc': float((probability.argmax(1) == labels[validation]).mean()),
                                'seconds': time.time() - started}
        print(f'S{s:02d}', records[f'S{s:02d}'], flush=True)
    write_json(OUT / 'training_complete.json', records)


def shared_validation_probability():
    """seed42两支(d12,d18)的388条验证概率，与calibrate阶段同一来源；返回(融合, 个人谱校正后融合)。"""
    from exp_individual_ratio_spectrum import covariance, spectral_score, revised_probability
    d12, d18 = np.load(NPZ[0]), np.load(NPZ[3])
    family = (d12['p_d_va'].astype(np.float64) + d18['p_d_va'].astype(np.float64)) / 2
    fused = W_SHARED * family + (1 - W_SHARED) * d12['p_c_va']
    selection = json.loads((SHARED / 'selection.json').read_text())
    # seed42的388条验证折：default_rng(42).permutation(2592)[:388]，同共享融合权重的选择折。
    iva = np.random.default_rng(42).permutation(2592)[:388]
    labels = d12['yva']
    base, personal, y = {}, {}, {}
    for i, s in enumerate(SUBJECTS):
        measurement = np.load(SHARED / f'S{s:02d}_measurement.npz')
        rows = measurement['rows']
        values = loadmat(DATA / f'BCIC_S{s:02d}_T.mat', variable_names=['x_train'])['x_train'].astype(np.float64)
        score = spectral_score(covariance(values[..., 124:562])[measurement['validation']], measurement['basis'],
                               measurement['personal']) / measurement['scale']
        gain = selection[f'S{s:02d}_fused_personal']['gain']
        base[s] = fused[rows]
        personal[s] = revised_probability(fused[rows], score, gain)
        y[s] = labels[rows]
        np.testing.assert_array_equal(iva[rows] % 288, measurement['validation'])
    return base, personal, y


def fuse():
    assert (OUT / 'training_complete.json').exists()
    assert not (OUT / 'selection.json').exists(), '权重已冻结'
    base_val, personal_val, y_val = shared_validation_probability()
    within_val = {s: np.load(OUT / f'S{s:02d}_within_val.npy').astype(np.float64) for s in SUBJECTS}
    yv = np.concatenate([y_val[s] for s in SUBJECTS])
    selection = {}
    for name, shared_val in (('baseline', base_val), ('personal', personal_val)):
        sv, wv = np.concatenate([shared_val[s] for s in SUBJECTS]), np.concatenate([within_val[s] for s in SUBJECTS])
        curve = {str(w): loss(w * wv + (1 - w) * sv, yv) for w in GRID}
        accuracy_curve = {str(w): float(((w * wv + (1 - w) * sv).argmax(1) == yv).mean()) for w in GRID}
        minimum = min(curve.values())
        w = next(g for g in GRID if curve[str(g)] <= minimum + 1e-9)
        selection[name] = {'w_within': w, 'val_ce_curve': curve, 'val_acc_curve': accuracy_curve,
                           'within_only_val_acc': accuracy_curve['1.0'], 'shared_only_val_acc': accuracy_curve['0.0']}
        print(name, 'w_within', w, 'val acc at w', accuracy_curve[str(w)], 'within/shared only',
              accuracy_curve['1.0'], accuracy_curve['0.0'], flush=True)
    write_json(OUT / 'selection.json', selection)
    write_json(OUT / 'selection_sha256.json', {p.name: digest(p) for p in sorted(OUT.glob('S*_within_*'))})

    # ---- E ----
    branches = [np.load(p) for p in NPZ]
    family = np.mean([b['p_deep'].astype(np.float64) for b in branches], 0)
    classic = np.mean([b['p_cls'].astype(np.float64) for b in branches], 0)
    fused_shared = W_SHARED * family + (1 - W_SHARED) * classic
    labels = branches[0]['yte'].reshape(9, 288)
    shared_E = {'baseline': fused_shared.reshape(9, 288, 4),
                'personal': np.load(SHARED / 'fused_predictions.npz')['personal'].reshape(9, 288, 4)}
    use_batched(True)
    within_E = []
    for i, s in enumerate(SUBJECTS):
        values, y = load(s, 'E')
        np.testing.assert_array_equal(y, labels[i])
        model = make_model(SEED)
        model.load_state_dict(torch.load(OUT / f'S{s:02d}_within_s{SEED}.pt', weights_only=True))
        within_E.append(probabilities(model, torch.tensor(values[:, None], device='cuda')).astype(np.float64))
        # 重载自检：验证折概率与训练时保存的一致。
        validation_values, _ = load(s, 'T')
        measurement = np.load(SHARED / f'S{s:02d}_measurement.npz')
        replay = probabilities(model, torch.tensor(validation_values[measurement['validation']][:, None], device='cuda'))
        np.testing.assert_allclose(replay, within_val[s], atol=2e-6, rtol=2e-6)
    within_E = np.stack(within_E)

    def per_person(p):
        return (p.argmax(-1) == labels).mean(1)

    def report(a):
        return {'accuracy': float(a.mean()), 'low4': float(a[LOW].mean()), 'high5': float(a[~LOW].mean()),
                'per_subject': {f'S{s:02d}': float(x) for s, x in zip(SUBJECTS, a)}}

    def compare(p, ref):
        c, r = p.argmax(-1) == labels, ref.argmax(-1) == labels
        diff = c.mean(1) - r.mean(1)
        signs = np.array(list(itertools.product((-1., 1.), repeat=9)))
        wins, losses = int((c & ~r).sum()), int((r & ~c).sum())
        return {'delta_pp': 100 * float(diff.mean()), 'subject_delta_pp': (100 * diff).tolist(),
                'low4_delta_pp': 100 * float(diff[LOW].mean()), 'high5_delta_pp': 100 * float(diff[~LOW].mean()),
                'subjects_up_down_tie': [int((diff > 1e-12).sum()), int((diff < -1e-12).sum()), int((np.abs(diff) <= 1e-12).sum())],
                'subject_signflip_p': float((np.abs((signs * diff).mean(1)) >= abs(diff.mean()) - 1e-12).mean()),
                'wins': wins, 'losses': losses,
                'exploratory_mcnemar_p': float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.}

    fused_E = {k: selection[k]['w_within'] * within_E + (1 - selection[k]['w_within']) * shared_E[k] for k in shared_E}
    results = {'selection': selection,
               'methods': {'within_crossfit_single_seed42': report(per_person(within_E)),
                           'shared_fusion': report(per_person(shared_E['baseline'])),
                           'shared_fusion_personal_spectrum': report(per_person(shared_E['personal'])),
                           'within+shared': report(per_person(fused_E['baseline'])),
                           'within+shared_personal_spectrum': report(per_person(fused_E['personal']))},
               'comparisons': {
                   'within+shared vs within': compare(fused_E['baseline'], within_E),
                   'within+shared_personal vs within': compare(fused_E['personal'], within_E),
                   'within+shared_personal vs within+shared': compare(fused_E['personal'], fused_E['baseline']),
                   'within+shared vs shared_fusion': compare(fused_E['baseline'], shared_E['baseline']),
                   'within+shared_personal vs shared_personal': compare(fused_E['personal'], shared_E['personal'])},
               'descriptive_E_weight_sweep_not_for_selection': {
                   str(w): {k: float(per_person(w * within_E + (1 - w) * shared_E[k]).mean()) for k in shared_E} for w in GRID},
               'extra_neural_training': 'nine within-subject MAtt, seed42 only'}
    write_json(OUT / 'within_shared_crossfit_fusion.json', results)
    np.savez(OUT / 'E_predictions.npz', within=within_E, labels=labels, **{f'shared_{k}': v for k, v in shared_E.items()},
             **{f'fused_{k}': v for k, v in fused_E.items()})
    for name, row in results['methods'].items():
        print(f"{name:34s} {100 * row['accuracy']:.4f}  low4 {100 * row['low4']:.2f}  high5 {100 * row['high5']:.2f}")
    for name, r in results['comparisons'].items():
        print(f"{name:44s} {r['delta_pp']:+.4f}pp up/down/tie {r['subjects_up_down_tie']} signflip p {r['subject_signflip_p']:.4f} "
              f"McNemar {r['wins']}/{r['losses']} p {r['exploratory_mcnemar_p']:.4f}")
        print('     per subject', [round(x, 2) for x in r['subject_delta_pp']])
    print('descriptive E sweep', {w: {k: round(100 * v, 2) for k, v in row.items()} for w, row in
                                  results['descriptive_E_weight_sweep_not_for_selection'].items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('train', 'fuse'), required=True)
    args = parser.parse_args()
    {'train': train, 'fuse': fuse}[args.stage]()
