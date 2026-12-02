"""协方差的分数阶相关化及 T 训练折类别结构测量（不含模型导入）。"""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ARMS = ('original', 'fixed_half', 'correlation', 'own', 'donor')


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def source_hashes(paths):
    return {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in map(Path, paths)}


def normalize_covariance(matrix, alpha):
    """正对角合同变换保持 SPD；保持原 trace 以隔离整体尺度变化。"""
    if not torch.is_tensor(alpha) and alpha == 0:
        return matrix
    alpha = torch.as_tensor(alpha, dtype=matrix.dtype, device=matrix.device)
    if alpha.ndim == 1:
        alpha = alpha[:, None, None]
    diagonal = matrix.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
    scale = torch.exp(-0.5 * alpha * diagonal.log())
    changed = matrix * scale.unsqueeze(-1) * scale.unsqueeze(-2)
    trace = diagonal.sum(-1, keepdim=True).unsqueeze(-1)
    new_trace = changed.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1)
    return changed * (trace / new_trace)


class CovCorrHook:
    def __init__(self):
        self.alpha = 0.0
        self.capture = False
        self.latest = None

    def __call__(self, module, inputs, output):
        if self.capture:
            self.latest = output.detach().cpu()
        return normalize_covariance(output, self.alpha)


def arm_alphas(arm, own_array):
    own = np.asarray(own_array, dtype=np.float64)
    return {'original': np.zeros_like(own), 'fixed_half': np.full_like(own, .5),
            'correlation': np.ones_like(own), 'own': own, 'donor': np.roll(own, -1)}[arm].copy()


def measure_alpha(covariances, labels, seed=42):
    """同一 C 的 log 相对方差与 Fisher-z 相关，各自按每维类内方差标定。

    每次按试次、按类分半，中心差的跨半乘积是去偏类间能量估计。
    先对所有维/类别/重复取均值，再整组截零，避免逐维截正的噪声偏差。
    alpha=(S_corr+.01)/(S_corr+S_power+.02) 仅为预先规定的启发式，
    不是互信息比例或最优指数推导；低能量时向 .5 收缩。
    """
    cov = np.asarray(covariances, dtype=np.float64)
    y = np.asarray(labels)
    assert cov.ndim == 4 and len(cov) == len(y) and set(y) == {0, 1, 2, 3}
    diagonal = np.diagonal(cov, axis1=-2, axis2=-1)
    assert np.isfinite(cov).all() and (diagonal > 0).all()
    power = np.log(diagonal / diagonal.sum(-1, keepdims=True))
    correlation = cov / np.sqrt(diagonal[..., :, None] * diagonal[..., None, :])
    iu = np.triu_indices(cov.shape[-1], k=1)
    fisher = np.arctanh(np.clip(correlation[..., iu[0], iu[1]], -.999999, .999999))
    rng = np.random.default_rng(seed)
    halves = []
    for _ in range(20):
        mask = np.zeros(len(y), dtype=bool)
        for c in range(4):
            indices = rng.permutation(np.flatnonzero(y == c))
            assert len(indices) >= 4
            mask[indices[:len(indices) // 2]] = True
        halves.append(mask)
    components = {}
    for name, values in [('power', power), ('correlation', fisher)]:
        x = values.reshape(len(y), -1)
        centers = np.stack([x[y == c].mean(0) for c in range(4)])
        variance = ((x - centers[y]) ** 2).sum(0) / (len(y) - 4)
        floor = max(float(variance.mean()) * 1e-4, 1e-12)
        scores = []
        for mask in halves:
            a = np.stack([x[mask & (y == c)].mean(0) for c in range(4)])
            b = np.stack([x[~mask & (y == c)].mean(0) for c in range(4)])
            a, b = a - a.mean(0), b - b.mean(0)
            scores.append(float((a * b / np.maximum(variance, floor)).mean()))
        energy = float(np.mean(scores))
        components[name] = dict(cross_half_energy=energy, positive_energy=max(energy, 0.),
                                split_energy=scores, n_features=x.shape[1], variance_floor=floor)
    sp, sc = [components[g]['positive_energy'] for g in ('power', 'correlation')]
    return dict(alpha=(sc + .01) / (sp + sc + .02), components=components,
                n_trials=len(y), n_per_class=np.bincount(y, minlength=4).tolist(),
                n_splits=20, pseudocount_per_group=.01, seed=seed,
                interpretation='per-coordinate standardized cross-half class energy, not information fractions; '
                               'learned E2R components, not anatomical electrode powers; T stability is not T-to-E stability')


def paired_subjects(reference, actual):
    difference = np.asarray(actual) - np.asarray(reference)
    signs = np.array(list(itertools.product((-1, 1), repeat=len(difference))))
    null = (signs * difference).mean(1)
    return dict(delta_pp=float(difference.mean() * 100), per_subject_delta_pp=(difference * 100).tolist(),
                improved=int((difference > 1e-12).sum()), declined=int((difference < -1e-12).sum()),
                tied=int((np.abs(difference) <= 1e-12).sum()),
                exact_signflip_p=float((np.abs(null) >= abs(difference.mean()) - 1e-12).mean()))


def check_geometry():
    torch.manual_seed(42)
    x = torch.randn(5, 3, 6, 6, dtype=torch.float64)
    cov = x @ x.mT + torch.eye(6, dtype=torch.float64) * .1
    cov /= cov.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    assert normalize_covariance(cov, 0.) is cov
    diagonal = cov.diagonal(dim1=-2, dim2=-1)
    corr = cov / (diagonal.sqrt()[..., :, None] * diagonal.sqrt()[..., None, :])
    minimum = float('inf')
    for alpha in (0., .5, 1., torch.linspace(0, 1, 5)):
        changed = normalize_covariance(cov, alpha)
        d = changed.diagonal(dim1=-2, dim2=-1)
        torch.testing.assert_close(d.sum(-1), diagonal.sum(-1))
        torch.testing.assert_close(changed / (d.sqrt()[..., :, None] * d.sqrt()[..., None, :]), corr)
        minimum = min(minimum, float(torch.linalg.eigvalsh(changed).min()))
    assert minimum > 0
    full = normalize_covariance(cov, 1.).diagonal(dim1=-2, dim2=-1)
    torch.testing.assert_close(full, diagonal.sum(-1, keepdim=True).expand_as(full) / 6)
    variable = cov[:2, :1].clone().requires_grad_()
    assert torch.autograd.gradcheck(lambda c: normalize_covariance(c, .37), (variable,))
    labels = np.repeat(np.arange(4), 10)
    fixture = np.tile(cov[:1].numpy(), (40, 1, 1, 1))
    first, second = measure_alpha(fixture, labels), measure_alpha(fixture, labels)
    assert first == second and first['alpha'] == .5
    own = np.arange(9) / 10
    np.testing.assert_array_equal(arm_alphas('donor', own), np.r_[own[1:], own[0]])
    assert np.all(arm_alphas('donor', own) != own)
    return dict(identity_exact=True, trace_preserved=True, correlation_preserved=True,
                equal_diagonal_alpha1=True, minimum_eigenvalue=minimum,
                double_precision_gradcheck=True, measurement_replay=True, donor_derangement=True)
