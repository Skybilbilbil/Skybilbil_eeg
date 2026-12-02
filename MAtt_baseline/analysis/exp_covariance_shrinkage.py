# -*- coding: utf-8 -*-
"""官方共享 T→E 下，检验保留特征方向的短窗协方差谱收缩。

复用 optimizer_projection 的固定划分和原优化器基线。
固定 lambda=.05 与同初值的可学习 lambda 各三 seed，验证先于 E 选择。
"""
import copy
import json
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.stats import binomtest

from exp_mixopt_d12 import (
    ROOT, WIN, STEP, ARGS, load_split, build_matt_model, MixOptimizer, sc,
)
from exp_optimizer_projection import probabilities

OUT = ROOT / 'MAtt_baseline' / 'results' / 'covariance_shrinkage'
REFERENCE = OUT.parent / 'optimizer_projection'
SEEDS = (42, 2024, 7)


class ShrunkCovariance(nn.Module):
    """C_lambda=(1-lambda)C+lambda tr(C)/n I，保持每个矩阵的特征方向。"""

    def __init__(self, covariance, learned):
        super().__init__()
        self.covariance = covariance
        self.logit = nn.Parameter(torch.tensor(float(np.log(.05 / .95))), requires_grad=learned)

    def forward(self, values):
        covariance = self.covariance(values)
        dimension = covariance.shape[-1]
        scale = covariance.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
        weight = self.logit.sigmoid()
        # lambda_min(C_lambda) >= lambda tr(C)/n，提高小谱值的下界。
        return (1 - weight) * covariance + weight * scale * torch.eye(
            dimension, device=covariance.device, dtype=covariance.dtype,
        )


def model_for(learned):
    model = build_matt_model(WIN, STEP, ARGS).cuda()
    model.ract1 = ShrunkCovariance(model.ract1, learned).cuda()
    return model


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('配对实验需 CUDA')
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((REFERENCE / 'protocol.json').read_text())
    protocol.update({'hypothesis': 'spectral shrinkage preserves directions and regularizes short-window covariance',
                     'optimizer': 'historical MixOptimizer', 'initial_lambda': .05,
                     'arms': ['fixed', 'learned'], 'reference': 'optimizer_projection/zero_point',
                     'selection': 'common T-validation full-family fusion accuracy; E evaluated after selection'})
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    split = np.load(REFERENCE / 'split.npz')
    train_index, val_index = split['train_index'], split['val_index']
    per = load_split()
    train_x = np.concatenate([p[0] for p in per]).astype(np.float32)
    train_y = np.concatenate([p[1] for p in per])
    test_x = np.concatenate([p[2] for p in per]).astype(np.float32)
    test_y = np.concatenate([p[3] for p in per])
    subjects = np.repeat(np.arange(9), 288)
    train_tensor = torch.tensor(train_x, device='cuda')
    label_tensor = torch.tensor(train_y, device='cuda')
    test_tensor = torch.tensor(test_x, device='cuda')
    # 用与原实验相同的数据、标准化与拟合公式生成经典验证概率。
    from exp_mixopt_d12 import bp, cov_tn, logvec, LDA
    features = logvec(cov_tn(bp(train_x)[:, :, 124:562]))
    mean = features[train_index].mean(0)
    scale = features[train_index].std(0) + 1e-6
    classic = LDA(solver='lsqr', shrinkage='auto').fit(
        (features[train_index] - mean) / scale, train_y[train_index],
    )
    val_classic = classic.predict_proba((features[val_index] - mean) / scale)
    training = {}
    for arm in ['fixed', 'learned']:
        training[arm] = {}
        for seed in SEEDS:
            started = time.time()
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            rng = np.random.default_rng(seed)
            model = model_for(arm == 'learned')
            optimizer = MixOptimizer(torch.optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()), lr=.0005, weight_decay=.02,
            ))
            best_loss = float('inf')
            best_state = None
            best_epoch = None
            for epoch in range(100):
                model.train()
                order = rng.permutation(train_index)
                for start in range(0, len(order) - 127, 128):
                    index = order[start:start + 128]
                    loss = F.cross_entropy(model(train_tensor[index].unsqueeze(1)), label_tensor[index])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                if epoch % 5 == 4:
                    model.eval()
                    with torch.no_grad():
                        val_loss = float(F.cross_entropy(
                            model(train_tensor[val_index].unsqueeze(1)), label_tensor[val_index],
                        ))
                    if val_loss < best_loss:
                        best_loss, best_epoch = val_loss, epoch + 1
                        best_state = copy.deepcopy(model.state_dict())
            model.load_state_dict(best_state)
            val_probability = probabilities(model, train_tensor[val_index])
            torch.save(best_state, OUT / f'{arm}_s{seed}.pt')
            np.save(OUT / f'{arm}_s{seed}_val.npy', val_probability)
            training[arm][str(seed)] = {'val_loss': best_loss, 'epoch': best_epoch,
                                       'lambda': float(model.ract1.logit.sigmoid()),
                                       'seconds': round(time.time() - started, 1)}
            print(arm, seed, training[arm][str(seed)], flush=True)
    selection = {}
    for arm in training:
        family = np.mean([np.load(OUT / f'{arm}_s{s}_val.npy') for s in SEEDS], axis=0)
        curve = {str(weight): float(((weight * family + (1 - weight) * val_classic).argmax(1)
                                     == train_y[val_index]).mean())
                 for weight in protocol['weight_grid']}
        selection[arm] = {'weight': float(max(curve, key=curve.get)), 'val_curve': curve,
                          'val_family': float((family.argmax(1) == train_y[val_index]).mean())}
    baseline_selection = json.loads((REFERENCE / 'selection.json').read_text())['zero_point']
    candidates = {'baseline': max(baseline_selection['val_curve'].values()),
                  **{arm: max(values['val_curve'].values()) for arm, values in selection.items()}}
    selection['selected_arm'] = max(candidates, key=candidates.get)
    (OUT / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    reference = np.load(REFERENCE / 'zero_point_predictions.npz')
    assert np.array_equal(reference['y'], test_y)
    test_classic = reference['classic']
    result = {'protocol': protocol, 'training': training, 'selection': selection, 'arms': {}}
    baseline_correct = reference['fused'].argmax(1) == test_y
    for arm in training:
        predictions = []
        for seed in SEEDS:
            model = model_for(arm == 'learned')
            model.load_state_dict(torch.load(OUT / f'{arm}_s{seed}.pt', weights_only=True))
            probability = probabilities(model, test_tensor)
            predictions.append(probability)
            training[arm][str(seed)]['test'] = sc(probability.argmax(1) == test_y, subjects)
        family = np.mean(predictions, axis=0)
        weight = selection[arm]['weight']
        fused = weight * family + (1 - weight) * test_classic
        correct = fused.argmax(1) == test_y
        wins, losses = int((correct & ~baseline_correct).sum()), int((baseline_correct & ~correct).sum())
        result['arms'][arm] = {'family': sc(family.argmax(1) == test_y, subjects),
                               'fused': sc(correct, subjects), 'weight': weight,
                               'wins': wins, 'losses': losses,
                               'paired_p': float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0}
        np.savez(OUT / f'{arm}_predictions.npz', single=np.stack(predictions), family=family,
                 fused=fused, classic=test_classic, y=test_y, subject=subjects)
    (OUT / 'covariance_shrinkage.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result['arms'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
