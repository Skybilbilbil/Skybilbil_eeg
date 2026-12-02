# -*- coding: utf-8 -*-
"""官方 T→E 共享协议下比较零点投影与当前点投影。

所有模型共用 T 内按被试×类别分层的验证折。先完成全部验证选择，
再评估 E。E 已用于历史探索，本实验属于配对复核。
"""
import copy
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.model_selection import train_test_split

from exp_mixopt_d12 import (
    ROOT, WIN, STEP, ARGS, load_split, bp, cov_tn, logvec, sc, LDA,
    build_matt_model, MixOptimizer,
)
from mAtt import StiefelParameter
from mAtt.utils import orthogonal_projection, retraction

OUT = ROOT / 'MAtt_baseline' / 'results' / 'optimizer_projection'
SEEDS = (42, 2024, 7)


class CurrentPointOptimizer(MixOptimizer):
    """保留原有 Adam 与 QR 路径，在保存的当前 W 处投影原始梯度。"""

    def step(self, closure=None):
        references = {}
        with torch.no_grad():
            for group in self.optimizer.param_groups:
                for parameter in group['params']:
                    if isinstance(parameter, StiefelParameter) and parameter.grad is not None:
                        references[parameter] = parameter.clone()
                        # Pi_W(G) = G - W sym(W^T G)，W 必须是清零前的当前点。
                        gradient = orthogonal_projection(parameter.grad, parameter)
                        parameter.grad.copy_(gradient)
                        parameter.zero_()
        loss = self.optimizer.step(closure)
        with torch.no_grad():
            for parameter, reference in references.items():
                parameter.copy_(retraction(parameter, reference))
        return loss


def probabilities(model, values):
    model.eval()
    with torch.no_grad():
        return torch.cat([
            model(values[i:i + 128].unsqueeze(1)).softmax(1).cpu()
            for i in range(0, len(values), 128)
        ]).numpy()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('配对研究需在 CUDA 上执行')
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        'data': 'official 128 Hz + transductive per-subject EA',
        'split_seed': 42, 'stratify': 'subject * 4 + class',
        'seeds': SEEDS, 'args': ARGS, 'epochs': 100,
        'learning_rate': 0.0005, 'weight_decay': 0.02,
        'selection': 'minimum T-validation cross entropy, then fusion accuracy',
        'weight_grid': [round(x, 2) for x in np.arange(0, 1.001, 0.05)],
        'scope': 'paired exploratory replication on previously inspected E',
    }
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    per = load_split()
    train_x = np.concatenate([p[0] for p in per]).astype(np.float32)
    train_y = np.concatenate([p[1] for p in per])
    test_x = np.concatenate([p[2] for p in per]).astype(np.float32)
    test_y = np.concatenate([p[3] for p in per])
    subjects = np.repeat(np.arange(9), 288)
    train_index, val_index = train_test_split(
        np.arange(len(train_y)), test_size=389, random_state=42,
        stratify=subjects * 4 + train_y,
    )
    np.savez(OUT / 'split.npz', train_index=train_index, val_index=val_index)
    train_tensor = torch.tensor(train_x, device='cuda')
    label_tensor = torch.tensor(train_y, device='cuda')
    test_tensor = torch.tensor(test_x, device='cuda')

    features = logvec(cov_tn(bp(train_x)[:, :, 124:562]))
    mean = features[train_index].mean(0)
    scale = features[train_index].std(0) + 1e-6
    classic = LDA(solver='lsqr', shrinkage='auto').fit(
        (features[train_index] - mean) / scale, train_y[train_index],
    )
    val_classic = classic.predict_proba((features[val_index] - mean) / scale)
    records = {}
    states = {}
    for arm, optimizer_class in [('zero_point', MixOptimizer),
                                 ('current_point', CurrentPointOptimizer)]:
        records[arm] = {}
        for seed in SEEDS:
            started = time.time()
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            rng = np.random.default_rng(seed)
            model = build_matt_model(WIN, STEP, ARGS).cuda()
            optimizer = optimizer_class(torch.optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=0.0005, weight_decay=0.02,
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
                        best_loss = val_loss
                        best_state = copy.deepcopy(model.state_dict())
                        best_epoch = epoch + 1
            model.load_state_dict(best_state)
            val_probability = probabilities(model, train_tensor[val_index])
            checkpoint = OUT / f'{arm}_s{seed}.pt'
            torch.save(best_state, checkpoint)
            states[(arm, seed)] = checkpoint
            np.save(OUT / f'{arm}_s{seed}_val.npy', val_probability)
            orth_error = max(float(torch.linalg.norm(
                p.T @ p - torch.eye(p.shape[1], device=p.device)
            )) for p in model.parameters() if isinstance(p, StiefelParameter))
            records[arm][str(seed)] = {
                'val_loss': best_loss, 'val_acc': float((val_probability.argmax(1) == train_y[val_index]).mean()),
                'epoch': best_epoch, 'orthogonality_error': orth_error,
                'seconds': round(time.time() - started, 1),
            }
            print(arm, seed, records[arm][str(seed)], flush=True)

    # 同一验证样本、同一完整三支族选择权重，并在读取 E 精度前落盘。
    selection = {}
    for arm in records:
        family_val = np.mean([np.load(OUT / f'{arm}_s{s}_val.npy') for s in SEEDS], axis=0)
        curve = {
            str(w): float(((w * family_val + (1 - w) * val_classic).argmax(1) == train_y[val_index]).mean())
            for w in protocol['weight_grid']
        }
        weight = float(max(curve, key=curve.get))
        selection[arm] = {'weight': weight, 'val_curve': curve,
                          'val_family': float((family_val.argmax(1) == train_y[val_index]).mean())}
    selection['selected_arm'] = max(records, key=lambda arm: max(selection[arm]['val_curve'].values()))
    (OUT / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')

    test_features = logvec(cov_tn(bp(test_x)[:, :, 124:562]))
    test_classic = classic.predict_proba((test_features - mean) / scale)
    result = {'protocol': protocol, 'training': records, 'selection': selection,
              'classic': sc(test_classic.argmax(1) == test_y, subjects), 'arms': {}}
    correctness = {}
    for arm in records:
        predictions = []
        for seed in SEEDS:
            model = build_matt_model(WIN, STEP, ARGS).cuda()
            model.load_state_dict(torch.load(states[(arm, seed)], weights_only=True))
            probability = probabilities(model, test_tensor)
            predictions.append(probability)
            result['training'][arm][str(seed)]['test'] = sc(probability.argmax(1) == test_y, subjects)
        family = np.mean(predictions, axis=0)
        weight = selection[arm]['weight']
        fused = weight * family + (1 - weight) * test_classic
        correctness[arm] = fused.argmax(1) == test_y
        result['arms'][arm] = {'family': sc(family.argmax(1) == test_y, subjects),
                               'fused': sc(correctness[arm], subjects), 'weight': weight}
        np.savez(OUT / f'{arm}_predictions.npz', family=family, fused=fused,
                 single=np.stack(predictions), classic=test_classic, y=test_y, subject=subjects)
    a, b = correctness['zero_point'], correctness['current_point']
    wins, losses = int((b & ~a).sum()), int((a & ~b).sum())
    result['paired_fusion'] = {'wins': wins, 'losses': losses,
                              'mcnemar_exact_p': float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0}
    (OUT / 'optimizer_projection.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'arms': result['arms'], 'paired': result['paired_fusion']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
