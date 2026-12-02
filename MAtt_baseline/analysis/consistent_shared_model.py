"""Shared MAtt variant with consistent electrode, window, and SPD operations."""

import math

import numpy as np
import torch
from torch import nn

from reproduce_shared_fusion import DIMS, WIN, model_for
from mAtt.mAtt import AttentionManifold, BCI2A_CHANNELS, MOTOR_CHANNEL_PRIOR
from mAtt.spd import SPDNorm, SPDVectorize


KEPT = np.array([MOTOR_CHANNEL_PRIOR[name] > 0 for name in BCI2A_CHANNELS])
N_WINDOWS = 4
TEMPERATURE = 4.0


def align_motor_channels(trials):
    """Fit EA on the supplied unlabeled batch, in the original 17-electrode space."""
    x = np.asarray(trials, dtype=np.float64)
    if x.ndim != 3 or tuple(x.shape[1:]) != (22, 562) or not len(x):
        raise ValueError("Expected nonempty (n, 22, 562) trials in BCI-2a electrode order")
    retained = x[:, KEPT]
    centered = retained - retained.mean(axis=-1, keepdims=True)
    channels = centered.transpose(1, 0, 2).reshape(KEPT.sum(), -1)
    reference = (channels @ channels.T) / channels.shape[1]
    trace = float(np.trace(reference))
    if not np.isfinite(trace) or trace <= 0:
        raise ValueError("EA requires a finite, nonzero reference covariance")
    eig, basis = np.linalg.eigh(reference / trace)
    inverse_root = (basis * (trace * np.maximum(eig, 1e-10)) ** -0.5) @ basis.T
    output = np.zeros_like(x, dtype=np.float32)
    output[:, KEPT] = np.einsum("ij,bjt->bit", inverse_root, centered)
    return output


class SpectralFunction(torch.autograd.Function):
    """Fréchet derivative via divided differences, including repeated eigenvalues."""

    @staticmethod
    def forward(ctx, matrix, operation, epsilon):
        matrix64 = matrix.double()
        eigenvalues, basis = torch.linalg.eigh((matrix64 + matrix64.mT) * 0.5)
        if operation == "log":
            positive = eigenvalues.clamp_min(epsilon)
            values = positive.log()
            derivative = torch.where(eigenvalues > epsilon, positive.reciprocal(), 0.0)
        elif operation == "exp":
            values = eigenvalues.exp()
            derivative = values
        else:
            root = torch.sqrt(eigenvalues.square() + 4 * epsilon)
            # Evaluate the same positive root on negative inputs without cancellation.
            negative_part = eigenvalues.clamp_max(0)
            values = torch.where(
                eigenvalues >= 0,
                (eigenvalues + root) * 0.5,
                2 * epsilon / (root - negative_part),
            )
            derivative = values.square() / (values.square() + epsilon)
        ctx.save_for_backward(eigenvalues, basis, values, derivative)
        return ((basis * values.unsqueeze(-2)) @ basis.mT).to(matrix.dtype)

    @staticmethod
    def backward(ctx, gradient):
        eigenvalues, basis, values, derivative = ctx.saved_tensors
        gap = eigenvalues.unsqueeze(-1) - eigenvalues.unsqueeze(-2)
        scale = torch.maximum(eigenvalues.abs().unsqueeze(-1), eigenvalues.abs().unsqueeze(-2))
        near = gap.abs() <= math.sqrt(torch.finfo(gap.dtype).eps) * scale
        difference = (values.unsqueeze(-1) - values.unsqueeze(-2)) / gap.masked_fill(near, 1.0)
        limit = (derivative.unsqueeze(-1) + derivative.unsqueeze(-2)) * 0.5
        divided = torch.where(near, limit, difference)
        gradient64 = gradient.double()
        symmetric = (gradient64 + gradient64.mT) * 0.5
        in_basis = basis.mT @ symmetric @ basis
        return (basis @ (divided * in_basis) @ basis.mT).to(gradient.dtype), None, None


def matrix_log(matrix):
    return SpectralFunction.apply(matrix, "log", 1e-6)


def matrix_exp(matrix):
    return SpectralFunction.apply(matrix, "exp", 0.0)


class FullTrialE2R(nn.Module):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.register_buffer("window", torch.hann_window(win))

    def forward(self, x):
        x = x.squeeze(-2)
        extent = x.shape[-1] - self.win
        starts = [round(i * extent / (N_WINDOWS - 1)) for i in range(N_WINDOWS)]
        frames = torch.stack([x[..., i:i + self.win] for i in starts], dim=1)
        weights = self.window.square()
        mean = (frames * weights).sum(dim=-1, keepdim=True) / weights.sum()
        weighted = (frames - mean) * self.window
        scatter = weighted @ weighted.mT
        trace = scatter.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        has_power = trace > torch.finfo(scatter.dtype).tiny
        divisor = torch.where(has_power, trace, 1.0)[..., None, None]
        identity = torch.eye(scatter.shape[-1], dtype=scatter.dtype, device=scatter.device)
        # A constant window contains no spatial direction. Avoid a huge
        # reciprocal in backward and use an isotropic, trace-one covariance.
        normal = torch.where(has_power[..., None, None], scatter / divisor, identity / scatter.shape[-1])
        return normal + 1e-5 * identity


class IsotropicSPDNorm(SPDNorm):
    def forward(self, input):
        log_input = matrix_log(input)
        if self.training:
            mean = log_input.mean(dim=(0, 1))
            with torch.no_grad():
                self.running_mean.lerp_(mean, self.momentum)
                self.num_batches_tracked.add_(1)
        else:
            mean = self.running_mean
        identity = torch.eye(mean.shape[-1], dtype=mean.dtype, device=mean.device)
        return matrix_exp(self.gamma * (log_input - mean) + self.beta * identity)


class ResidualAttention(AttentionManifold):
    tensor_log = staticmethod(matrix_log)
    tensor_exp = staticmethod(matrix_exp)

    def _head_prob(self, query, key):
        delta = matrix_log(query)[:, :, None] - matrix_log(key)[:, None, :]
        logits = -delta.square().sum(dim=(-2, -1)) / TEMPERATURE
        if self.prior_bias is not None:
            logits = logits + self.prior_bias
        return logits.softmax(dim=-1)

    def LogEuclideanMean(self, weight, cov):
        values = matrix_log(cov).flatten(2)
        return matrix_exp((0.5 * (values + weight @ values)).reshape_as(cov))


class SpectralRectifier(nn.Module):
    def forward(self, matrix):
        return SpectralFunction.apply(matrix, "rectify", 1e-4)


def corrected_model_for(dim, device):
    if dim not in DIMS:
        raise ValueError(f"Unsupported attention dimension: {dim}")
    model = model_for(dim, device)
    old_attention = model.att2
    # Keep the baseline's seeded Q/K/V initialization and lazy-head RNG sequence.
    with torch.random.fork_rng(devices=[]):
        attention = ResidualAttention(old_attention.d_in, dim, local_radius=N_WINDOWS - 1)
    attention.load_state_dict(old_attention.state_dict())
    model.channel_weight = None
    model.ract1 = FullTrialE2R(WIN)
    model.spdnorm = IsotropicSPDNorm(old_attention.d_in)
    model.att2 = attention
    model.ract2 = SpectralRectifier()
    model.tangent = nn.Sequential(MatrixLog(), SPDVectorize(dim))
    return model.to(device)


class MatrixLog(nn.Module):
    def forward(self, matrix):
        return matrix_log(matrix)
