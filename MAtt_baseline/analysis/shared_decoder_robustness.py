"""Compatible d12 inference for the frozen display decoder."""

import torch

from reproduce_shared_fusion import model_for
from mAtt.mAtt import signal2spd


def _normalize_scatter(cov, constant):
    trace = cov.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    # A zero-energy window has no preferred direction. Use trace-one I / C.
    no_direction = trace.isfinite() & (constant[..., None, None] | (trace < torch.finfo(cov.dtype).tiny))
    safe_trace = torch.where(no_direction, 1.0, trace)
    eye = torch.eye(cov.shape[-1], dtype=cov.dtype, device=cov.device)
    normalized = torch.where(no_direction, eye / cov.shape[-1], cov / safe_trace)
    return normalized + 1e-5 * eye


class GuardedWindowCovariance(signal2spd):
    def _cov(self, x, w=None):
        # Keep the frozen d12 centering, weighting and order of operations.
        if w is None:
            constant = (x == x[..., :1]).all(dim=(-2, -1))
            x = x - x.mean(dim=-1, keepdim=True)
            denom = x.shape[-1] - 1
        else:
            w = w.reshape(-1, 1, x.shape[-1])
            # Centering a constant in finite precision can leave a nonzero
            # roundoff residual. Check only samples supported by the window.
            index = w.abs().argmax(dim=-1, keepdim=True).expand(x.shape[0], x.shape[1], 1)
            constant = ((x == x.gather(-1, index)) | (w == 0)).all(dim=(-2, -1))
            x = (x - (x * w).sum(dim=-1, keepdim=True) / w.sum(dim=-1, keepdim=True)) * w
            denom = w.square().sum(dim=-1, keepdim=True)
        return _normalize_scatter(x @ x.mT / denom, constant)


def build_robust_d12(device):
    """Build the original d12 state-dict layout with guarded window covariance."""
    model = model_for(12, device)
    model.ract1.signal2spd = GuardedWindowCovariance()
    return model
