"""九人共享 T→E。按同一折训练残差流形注意力和等权对照。"""
import argparse
import hashlib
import json

import numpy as np
import torch
from scipy.special import softmax
from scipy.stats import binomtest
from torch import nn
from torch.nn.functional import cross_entropy

from audit_common_personal_closure import changes, predictions_metrics
from exp_mixopt_d12 import MixOptimizer, ROOT, load_split
from reproduce_shared_fusion import OUT as REFERENCE
from reproduce_shared_fusion import classic_features, model_for, predict_deep


OUT = ROOT / 'MAtt_baseline' / 'results' / 'residual_manifold_attention'
TEMPERATURE = 4.0
EPOCHS = 100


class ResidualManifoldAttention(nn.Module):
    """单头全窗注意力。保留各窗口自身的投影协方差。"""

    def __init__(self, attention, adaptive):
        super().__init__()
        self.attention = attention
        self.adaptive = adaptive
        self.trial_fraction = 0.0
        self.register_buffer('fixed_weights', None, persistent=False)

    def attention_prob(self, x):
        if self.fixed_weights is not None and self.trial_fraction == 0:
            return self.fixed_weights.expand(len(x), -1, -1)
        windows = x.shape[1]
        if not self.adaptive:
            return x.new_full((len(x), windows, windows), 1.0 / windows)
        q = self.attention.tensor_log(self.attention.q_trans(x))
        k = self.attention.tensor_log(self.attention.k_trans(x))
        # 第 i 个 query 在所有 key 上归一化。温度保留距离差，同时减弱硬选窗。
        d2 = (q[:, :, None] - k[:, None, :]).square().sum(dim=(-1, -2))
        weights = torch.softmax(-d2 / TEMPERATURE, dim=-1)
        if self.fixed_weights is None:
            return weights
        return torch.lerp(self.fixed_weights, weights, self.trial_fraction)

    def forward(self, x):
        x = x.float()
        v = self.attention.tensor_log(self.attention.v_trans(x))
        context = (self.attention_prob(x) @ v.flatten(2)).reshape_as(v)
        # Log Y_i = 0.5 Log V_i + 0.5 Σ_j a_ij Log V_j。
        y = self.attention.tensor_exp((v + context) * 0.5)
        d = y.shape[-1]
        return y.reshape(-1, d, d), [y.shape[0], y.shape[1], -1]


def residual_model(device, adaptive):
    model = model_for(12, device)
    model.att2 = ResidualManifoldAttention(model.att2, adaptive)
    return model


def fit(seed, device, x, y, train, val, adaptive):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    np.testing.assert_array_equal(rng.permutation(len(x)), np.r_[val, train])
    model = residual_model(device, adaptive)
    optimizer = MixOptimizer(torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=.02))
    best = float('inf')
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = rng.permutation(train)
        for start in range(0, len(order) - 127, 128):
            batch = order[start:start + 128]
            optimizer.zero_grad()
            loss = cross_entropy(model(x[batch].unsqueeze(1)), y[batch])
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0:
            model.eval()
            with torch.inference_mode():
                score = float(cross_entropy(model(x[val].unsqueeze(1)), y[val]))
            if score < best:
                best = score
                state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                selection = {'epoch': epoch, 'validation_nll': best}
            if epoch % 20 == 0:
                print(f'adaptive={adaptive} epoch={epoch} validation_nll={score:.5f}', flush=True)
    print(f'adaptive={adaptive} selected={selection}', flush=True)
    model.load_state_dict(state)
    return model, state, selection


@torch.inference_mode()
def route_weights(model, x, device):
    return torch.cat([
        model.att2.attention_prob(model._shared_backbone(batch.to(device).unsqueeze(1))).cpu()
        for batch in x.split(128)
    ])


def attention_summary(weights):
    uniform = 1 / weights.shape[-1]
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
    return {
        'mean_row_maximum': float(weights.amax(-1).mean()),
        'mean_absolute_deviation_from_uniform': float((weights - uniform).abs().mean()),
        'normalized_entropy': float(
            -(weights * weights.clamp_min(1e-12).log()).sum(-1).mean() / np.log(weights.shape[-1])
        ),
        'mean_matrix': weights.mean(0).tolist(),
        'mean_trial_sd_at_fixed_window_pair': float(weights.std(0).mean()),
    }


def paired_report(probabilities, labels):
    pairs = [
        ('adaptive', 'uniform'),
        ('adaptive', 'adaptive_uniform_eval'),
        ('adaptive', 'adaptive_static_eval'),
        ('adaptive', 'original'),
        ('uniform', 'original'),
    ]
    summary = {}
    for test, ref in pairs:
        comparison = changes(probabilities[test], probabilities[ref], labels)
        wins, losses = comparison['wins'], comparison['losses']
        comparison['mcnemar_p_descriptive'] = (
            float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0
        )
        net = np.array(list(comparison['per_subject_net'].values()))
        comparison['subject_wins_ties_losses'] = [int((net > 0).sum()), int((net == 0).sum()),
                                                   int((net < 0).sum())]
        summary[f'{test}_vs_{ref}'] = comparison
    return summary


def other_probabilities(reference, x, device):
    model = model_for(18, device).eval()
    model.load_state_dict(reference['deep'][18])
    d18 = predict_deep(model, x, device)
    features = (classic_features(x) - reference['mean'].numpy()) / reference['scale'].numpy()
    classic = softmax(features @ reference['coef'].numpy().T + reference['intercept'].numpy(), axis=1)
    return d18, classic


def fuse(d12, d18, classic, deep_weight):
    return (1 - deep_weight) * classic + deep_weight * (d18 + d12) / 2


def calibrate(frozen, reference, per, device):
    x_t = torch.tensor(np.concatenate([part[0] for part in per]), dtype=torch.float32)
    y_t = np.concatenate([part[1] for part in per])
    val = np.random.default_rng(frozen['seed']).permutation(len(x_t))[:388]
    labels = y_t[val]
    x_val = x_t[val]
    d18, classic = other_probabilities(reference, x_val, device)
    model = residual_model(device, adaptive=True).eval()
    model.load_state_dict(frozen['states']['adaptive'])
    model.att2.fixed_weights = frozen['static_weights'].to(device)
    deep_weight = reference['weight']
    curve = {}
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        model.att2.trial_fraction = fraction
        d12 = predict_deep(model, x_val, device)
        prob = fuse(d12, d18, classic, deep_weight)
        nll = -np.log(prob[np.arange(len(labels)), labels]).mean()
        curve[fraction] = {'nll': float(nll), 'correct': int((prob.argmax(1) == labels).sum())}
    chosen = min(curve, key=lambda fraction: curve[fraction]['nll'])
    selection = {'trial_fraction': chosen, 'T_validation_count': len(labels), 'curve': curve}
    with (OUT / 'T_attention_calibration.json').open('x') as f:
        json.dump(selection, f, indent=2, allow_nan=False)
    print('T calibration', selection)

    x_e = torch.tensor(np.concatenate([part[2] for part in per]), dtype=torch.float32)
    y_e = np.concatenate([part[3] for part in per])
    d18, classic = other_probabilities(reference, x_e, device)
    model.att2.trial_fraction = chosen
    d12 = predict_deep(model, x_e, device)
    fused = fuse(d12, d18, classic, deep_weight)
    with np.load(OUT / 'E_predictions.npz') as cache:
        np.testing.assert_array_equal(y_e, cache['labels'])
        metrics = predictions_metrics({'selected_single': d12, 'selected_fused': fused}, y_e)
        comparisons = {ref: changes(fused, cache[f'fused_{ref}'], y_e)
                       for ref in ('original', 'adaptive', 'adaptive_static_eval')}
        if chosen in (0, 1):
            ref = 'adaptive' if chosen == 1 else 'adaptive_static_eval'
            np.testing.assert_allclose(fused, cache[f'fused_{ref}'], atol=1e-6, rtol=1e-5)
    with (OUT / 'attention_calibration_results.json').open('x') as f:
        json.dump({'metrics': metrics, 'vs_fused_references': comparisons}, f, indent=2, allow_nan=False)
    np.savez_compressed(OUT / 'E_calibrated_predictions.npz', labels=y_e, single=d12, fused=fused)
    print('E calibration', {key: value['correct'] for key, value in metrics.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True, choices=[42])
    parser.add_argument('--stage', choices=['train', 'evaluate', 'calibrate'], required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    reference_path = REFERENCE / 'shared_bundle_s42.pt'
    reference_hash = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    reference = torch.load(reference_path, map_location='cpu', weights_only=True)
    assert reference['seed'] == args.seed
    assert reference_hash == json.loads((REFERENCE / 'results.json').read_text())['bundle_sha256']

    per = load_split()  # EA 沿用该项目 T+E 的未标注协方差统计。
    path = OUT / 'residual_models_s42.pt'
    if args.stage == 'train':
        x = torch.tensor(np.concatenate([part[0] for part in per]), dtype=torch.float32, device=device)
        y = torch.tensor(np.concatenate([part[1] for part in per]), device=device)
        order = np.random.default_rng(args.seed).permutation(len(x))
        val, train = order[:388], order[388:]
        OUT.mkdir(parents=True, exist_ok=True)
        assert not path.exists()
        states, records = {}, {}
        for name in ('uniform', 'adaptive'):
            model, states[name], records[name] = fit(args.seed, device, x, y, train, val, name == 'adaptive')
        # 提取静态权重对照。每个窗对的常量只从训练折平均得到。
        weights_t = route_weights(model, x[train], device)
        frozen = {'states': states, 'static_weights': weights_t.mean(0), 'seed': args.seed,
                  'reference_sha256': reference_hash}
        with path.open('xb') as f:
            torch.save(frozen, f)
        records.update({'train_count': len(train), 'validation_count': len(val), 'epochs': EPOCHS,
                        'temperature': TEMPERATURE, 'residual_mix': .5, 'fit_attention': attention_summary(weights_t),
                        'reference_sha256': reference_hash, 'candidate_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        with (OUT / 'T_selection.json').open('x') as f:
            json.dump(records, f, indent=2, allow_nan=False)
        return

    selection = json.loads((OUT / 'T_selection.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == selection['candidate_sha256']
    frozen = torch.load(path, map_location='cpu', weights_only=True)
    assert frozen['seed'] == args.seed and frozen['reference_sha256'] == reference_hash
    if args.stage == 'calibrate':
        calibrate(frozen, reference, per, device)
        return
    x = torch.tensor(np.concatenate([part[2] for part in per]), dtype=torch.float32)
    y = np.concatenate([part[3] for part in per])
    reference_model = model_for(12, device).eval()
    reference_model.load_state_dict(reference['deep'][12])
    single = {'original': predict_deep(reference_model, x, device)}
    for name in ('uniform', 'adaptive'):
        model = residual_model(device, name == 'adaptive').eval()
        model.load_state_dict(frozen['states'][name])
        single[name] = predict_deep(model, x, device)
    weights_e = route_weights(model, x, device)
    model.att2.adaptive = False
    single['adaptive_uniform_eval'] = predict_deep(model, x, device)
    model.att2.fixed_weights = frozen['static_weights'].to(device)
    single['adaptive_static_eval'] = predict_deep(model, x, device)

    d18, classic = other_probabilities(reference, x, device)
    fused = {name: fuse(prob, d18, classic, reference['weight']) for name, prob in single.items()}
    with np.load(REFERENCE / 'E_predictions.npz') as cache:
        np.testing.assert_array_equal(cache['labels'], y)
        np.testing.assert_allclose(fused['original'], cache['fusion'], rtol=1e-4, atol=1e-5)
        np.testing.assert_array_equal(fused['original'].argmax(1), cache['fusion'].argmax(1))
    result = {
        'n_E': len(y),
        'scope': 'Paired exploratory E evaluation. Replace only d12 in the two-member depth and classic fusion.',
        'single': predictions_metrics(single, y),
        'fused': predictions_metrics(fused, y),
        'adaptive_attention_E': attention_summary(weights_e),
        'single_paired': paired_report(single, y),
        'fused_paired': paired_report(fused, y),
    }
    with (OUT / 'results.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    np.savez_compressed(OUT / 'E_predictions.npz', labels=y, attention=weights_e.numpy(),
                        **{f'single_{key}': value for key, value in single.items()},
                        **{f'fused_{key}': value for key, value in fused.items()})
    for group in ('single', 'fused'):
        print(group, {name: round(value['accuracy'] * 100, 4) for name, value in result[group].items()})
    print('adaptive_attention_E', result['adaptive_attention_E'])


if __name__ == '__main__':
    main()
