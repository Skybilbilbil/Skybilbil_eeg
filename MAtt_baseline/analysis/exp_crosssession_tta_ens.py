# -*- coding: utf-8 -*-
"""在验证集选权重的集成上再加 TTA(时间平移平均),全部秒级。"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'MAtt_baseline'))
sys.path.insert(0, str(ROOT / 'preprocess'))
from utils.functions import build_matt_model                       # noqa: E402

DATA = ROOT / 'saved_data' / 'matt_official_data' / 'data' / 'BCICIV_2a_mat'
OUT = ROOT / 'MAtt_baseline' / 'results' / 'crosssession_hybrid'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
WIN, STEP = 192, 96
SUBJ = [f'S{i+1:02d}' for i in range(9)]
LOW, HIGH = [1, 3, 4, 5], [0, 2, 6, 7, 8]
ARGS = dict(n_classes=4, d_attn_in=20, d_attn_out=18, local_radius=6,
            anchor_stride=None, n_heads=1, dropout=0.3, conv2_separable=False)


from _analysis_common import cov_tn, logvec, bp, load_split, grp  # noqa: E402


def sc(ok, sb):
    per = {SUBJ[i]: float(ok[sb == i].mean()) for i in range(9)}
    lo, hi = grp(per)
    return float(ok.mean()), lo, hi


def main():
    per = load_split()
    Xtr = np.concatenate([p[0] for p in per], 0).astype(np.float32)
    ytr = np.concatenate([p[1] for p in per], 0)
    Xte = np.concatenate([p[2] for p in per], 0).astype(np.float32)
    yte = np.concatenate([p[3] for p in per], 0)
    sb = np.concatenate([np.full(288, i, dtype=np.int64) for i in range(9)])

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(Xtr))
    nva = int(0.15 * len(Xtr))
    iva, itr = idx[:nva], idx[nva:]
    ya = ytr[itr]
    yv = ytr[iva]

    net = build_matt_model(WIN, STEP, ARGS).to(DEV)
    net.load_state_dict(torch.load(OUT / 'net_s42.pt', map_location=DEV))
    net.eval()

    def logits(X):
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 128):
                out.append(net(torch.tensor(X[i:i + 128]).to(DEV).unsqueeze(1)).cpu())
        return torch.cat(out, 0)

    def tta_prob(X, shifts=(-4, -2, 0, 2, 4)):
        ps = []
        for s in shifts:
            Xs = np.roll(X, s, axis=-1) if s else X
            ps.append(Fn.softmax(logits(Xs), 1))
        return torch.stack(ps, 0).mean(0).numpy()

    Ltr = logvec(cov_tn(bp(Xtr)[:, :, 124:562]))
    Lte = logvec(cov_tn(bp(Xte)[:, :, 124:562]))
    mu, sg = Ltr[itr].mean(0, keepdims=True), Ltr[itr].std(0, keepdims=True) + 1e-6
    clf = LDA(solver='lsqr', shrinkage='auto').fit((Ltr[itr] - mu) / sg, ya)
    pv_cls = clf.predict_proba((Ltr[iva] - mu) / sg)
    pe_cls = clf.predict_proba((Lte - mu) / sg)

    for tag, pv_dp, pe_dp in (
            ('plain', Fn.softmax(logits(Xtr[iva]), 1).numpy(), Fn.softmax(logits(Xte), 1).numpy()),
            ('TTA5', tta_prob(Xtr[iva]), tta_prob(Xte))):
        best = None
        for w in np.arange(0.0, 0.95, 0.1):
            p = w * pv_dp + (1 - w) * pv_cls
            ov = float((p.argmax(1) == yv).mean())
            if best is None or ov > best[1]:
                best = (float(w), ov)
        p = best[0] * pe_dp + (1 - best[0]) * pe_cls
        ov, lo, hi = sc(p.argmax(1) == yte, sb)
        print('%-6s w=%.1f (val %.2f%%) -> test %.2f%%  (低四 %.1f / 高五 %.1f)'
              % (tag, best[0], 100 * best[1], 100 * ov, 100 * lo, 100 * hi), flush=True)

    ov0, lo0, hi0 = sc(pe_cls.argmax(1) == yte, sb)
    print('经典单独 %.2f%% (低四 %.1f / 高五 %.1f)' % (100 * ov0, 100 * lo0, 100 * hi0))


if __name__ == '__main__':
    main()
