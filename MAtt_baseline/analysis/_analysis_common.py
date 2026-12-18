# -*- coding: utf-8 -*-
"""Shared helpers for the exploratory analysis scripts.

These consolidate the exact duplicate function bodies found by nanolize across
``MAtt_baseline/analysis``. Keep the numeric expressions identical to the
original per-script definitions.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy import io, signal

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / 'MAtt_baseline', ROOT / 'preprocess'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from alignment import apply_ea_to_numpy, compute_ea_matrix_from_numpy  # noqa: E402

DATA = ROOT / 'saved_data' / 'matt_official_data' / 'data' / 'BCICIV_2a_mat'
SUBJ = [f'S{i + 1:02d}' for i in range(9)]
LOW, HIGH = [1, 3, 4, 5], [0, 2, 6, 7, 8]


def load_split():
    per = []
    for s in range(1, 10):
        Xs, ys = [], []
        for part, xk, yk in (('T', 'x_train', 'y_train'), ('E', 'x_test', 'y_test')):
            m = io.loadmat(str(DATA / ('BCIC_S%02d_%s.mat' % (s, part))))
            Xs.append(np.asarray(m[xk], dtype=np.float64))
            ys.append(np.asarray(m[yk]).reshape(-1).astype(np.int64))
        X = np.concatenate(Xs, 0)
        H = apply_ea_to_numpy(X, compute_ea_matrix_from_numpy(X))
        per.append((H[:288], ys[0], H[288:], ys[1]))
    return per


def cov_tn(x):
    xc = x - x.mean(-1, keepdims=True)
    C = np.einsum('bct,bet->bce', xc, xc) / xc.shape[-1]
    return C * (C.shape[1] / np.trace(C, axis1=1, axis2=2)[:, None, None])


def group(per):
    return (float(np.mean([per[SUBJ[i]] for i in LOW])),
            float(np.mean([per[SUBJ[i]] for i in HIGH])))


def logvec(C):
    w, V = np.linalg.eigh(C.astype(np.float64))
    w = np.maximum(w, 1e-12)
    L = np.einsum('nij,nj,nkj->nik', V, np.log(w), V)
    d = L.shape[-1]
    iu = np.triu_indices(d)
    v = L[:, iu[0], iu[1]].copy()
    v[:, iu[0] != iu[1]] *= np.sqrt(2)
    return v


def bp(X, lo=8.0, hi=40.0, fs=128, order=4):
    b, a = signal.butter(order, [lo / (fs / 2), hi / (fs / 2)], btype='band')
    return signal.filtfilt(b, a, X, axis=-1)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def spdvec22(M):
    iu = np.triu_indices(22)
    v = M[iu].copy()
    v[iu[0] != iu[1]] *= np.sqrt(2)
    return v


def le22(A):
    w, V = np.linalg.eigh(A.astype(np.float64))
    w = np.maximum(w, 1e-12)
    return np.stack([spdvec22((V[i] * np.log(w[i])) @ V[i].T) for i in range(len(A))])


def sc3(ok, sb):
    per = {SUBJ[i]: float(ok[sb == i].mean()) for i in range(9)}
    lo, hi = grp(per)
    return float(ok.mean()), lo, hi


def sc4(ok, sb):
    per = {SUBJ[i]: float(ok[sb == i].mean()) for i in range(9)}
    lo, hi = grp(per)
    return float(ok.mean()), lo, hi, per


def nll(y, probability):
    return float(-np.log(probability[np.arange(len(y)), y].clip(1e-15)).mean())


def score(p, y, sb):
    ok = p.argmax(1) == y
    ps = {SUBJ[i]: float(ok[sb == i].mean()) for i in range(9)}
    l4, h5 = grp(ps)
    return float(ok.mean()), l4, h5, ps


def cov_tn_eps(S):
    s = S.astype(np.float64)
    s = s - s.mean(axis=2, keepdims=True)
    C = np.einsum('nct,ndt->ncd', s, s) / s.shape[-1]
    return C / (np.trace(C, axis1=1, axis2=2)[:, None, None] + 1e-30)


def cov_seg(seg):
    s = seg - seg.mean(axis=2, keepdims=True)
    return np.einsum('nct,ndt->ncd', s, s) / seg.shape[-1]


def le_feats(C):
    C = C / (np.trace(C, axis1=1, axis2=2)[:, None, None] + 1e-30)
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 1e-12, None)
    L = (V * np.log(w)[:, None, :]) @ np.transpose(V, (0, 2, 1))
    iu = np.triu_indices(C.shape[1])
    return L[:, iu[0], iu[1]]


def load_official_ea():
    per = []
    for s in range(1, 10):
        Xs, ys = [], []
        for part, xk, yk in (('T', 'x_train', 'y_train'), ('E', 'x_test', 'y_test')):
            m = io.loadmat(str(DATA / ('BCIC_S%02d_%s.mat' % (s, part))))
            Xs.append(np.asarray(m[xk], dtype=np.float64))
            ys.append(np.asarray(m[yk]).reshape(-1).astype(np.int64))
        X = np.concatenate(Xs, 0)
        per.append((apply_ea_to_numpy(X, compute_ea_matrix_from_numpy(X)),
                    np.concatenate(ys, 0)))
    return per


def load_all_pkl():
    from utils.dataset import load_preprocessed_dataset, split_train_valid_test
    data, _ = load_preprocessed_dataset(str(ROOT / 'saved_data' / 'preprocessed_data_bci2a_raw_ica.pkl'))
    X = np.concatenate([data[s][0] for s in range(len(data))], axis=0)
    y = np.concatenate([data[s][1] for s in range(len(data))], axis=0)
    sub = np.concatenate([np.full(len(data[s][1]), s, dtype=np.int64) for s in range(len(data))])
    o = split_train_valid_test(X, y, train_ratio=0.70, valid_ratio=0.15, random_state=42, others=[sub])
    return (o[0], o[1], o[6]), (o[2], o[3], o[7]), (o[4], o[5], o[8])


def med2(F, n=800, seed=1):
    r = np.random.default_rng(seed).choice(len(F), min(n, len(F)), replace=False)
    d2 = ((F[r][:, None, :] - F[r][None, :, :]) ** 2).sum(-1)
    return float(np.median(d2[np.triu_indices(len(r), 1)]))


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def isqrtm(R):
    w, V = np.linalg.eigh(R)
    return (V / np.sqrt(np.maximum(w, 1e-12))) @ V.T


def tangent_at(C, Ris):
    M = Ris @ C @ Ris
    w, V = np.linalg.eigh(M)
    L = (V * np.log(np.clip(w, 1e-12, None))) @ V.T
    iu = np.triu_indices(C.shape[0])
    return L[iu]


def sc3_idx(ok, sb):
    per = {i: float(ok[sb == i].mean()) for i in range(9)}
    return (float(ok.mean()),
            float(np.mean([per[i] for i in LOW])),
            float(np.mean([per[i] for i in HIGH])))


def spdvec_batch(M):
    d = M.shape[-1]
    iu = np.triu_indices(d)
    v = M[:, iu[0], iu[1]].copy()
    v[:, iu[0] != iu[1]] *= np.sqrt(2)
    return v


def logvec_batch(C):
    w, V = np.linalg.eigh(C.astype(np.float64))
    w = np.maximum(w, 1e-12)
    L = np.einsum('nij,nj,nkj->nik', V, np.log(w), V)
    return spdvec_batch(L)


def nll_prob(probability, labels):
    return float(-np.log(np.maximum(probability[np.arange(len(labels)), labels], 1e-15)).mean())


def pack_scores(ok, sub):
    per = {SUBJ[i]: float(ok[sub == i].mean()) for i in range(9)}
    return {'pooled': float(ok.mean()),
            'low4': float(np.mean([per[SUBJ[i]] for i in LOW])),
            'high5': float(np.mean([per[SUBJ[i]] for i in HIGH])),
            'per_subject': per}


def embed(enc, X):
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    enc.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            out.append(enc(torch.tensor(X[i:i + 1024], dtype=torch.float32).to(dev)).cpu().numpy())
    return np.concatenate(out, 0)


def accs(net, x_t, y_np, sub_te):
    import torch
    net.eval()
    with torch.no_grad():
        pred = net(x_t).argmax(1).cpu().numpy()
    ok = pred == y_np
    per = {f'S{s + 1:02d}': round(float(ok[sub_te == s].mean()), 4) for s in range(9) if (sub_te == s).sum() > 0}
    return round(float(ok.mean()), 4), per


# Aliases used by some analysis scripts.
grp = group
bandpass = bp
load_official = load_split
