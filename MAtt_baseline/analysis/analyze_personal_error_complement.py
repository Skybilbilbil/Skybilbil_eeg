"""原版逐人 MAtt seed42 错例诊断；复用 T 日材料和原有选权，零训练。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from exp_individual_ratio_spectrum import (
    DATA, ROOT, PAIRS, covariance, spectral_score, revised_probability, write_json,
)

RES = ROOT / 'MAtt_baseline/results'
BASE = RES / 'individual_csp_init'
SPEC = RES / 'individual_ratio_spectrum'
MU = RES / 'report_mu_prior/mu_hand_predictions.npz'
OUT = RES / 'personal_error_complement'
SPECTRA = ('personal', 'pooled', 'donor')
MUS = ('matched', 'fixed10', 'channel_permuted', 'donor')
CLASSES = ('left', 'right', 'feet', 'tongue')
LOW = (2, 4, 5, 6)


def pair_contrasts(cov, basis, spectrum):
    # 正值支持 b：剖掉试次整体幅度后的 log p(x|b) - log p(x|a)。
    q = np.einsum('pdi,nde,pei->npi', basis, cov, basis)
    return -.5 * (np.log(spectrum).sum(1) + cov.shape[-1] * np.log(
        (q / spectrum).sum(-1) / q.sum(-1)))


def counts(mask, support):
    return {k: int((mask & s).sum()) for k, s in support.items()}


def changes(y, base, other, mask):
    a, b = base == y, other == y
    wins, losses = int((mask & ~a & b).sum()), int((mask & a & ~b).sum())
    return dict(fixed=wins, spoiled=losses, net=wins-losses, correct=int((mask & b).sum()))


def check():
    c = np.array([np.diag([1., 1.]), np.diag([5., 1.])])
    w = np.broadcast_to(np.eye(2), (6, 2, 2))
    sp = np.broadcast_to([5., 1.], (6, 2))
    first = pair_contrasts(c, w, sp)[:, 0]
    assert first[0] < 0 < first[1]
    np.testing.assert_allclose(pair_contrasts(7*c, w, sp)[:, 0], first, atol=1e-15)
    np.testing.assert_array_equal(pair_contrasts(c, w, np.ones_like(sp)), 0.)
    y, base, other = map(np.array, ([0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 1, 0]))
    assert changes(y, base, other, np.ones(4, dtype=bool)) == dict(fixed=1, spoiled=1, net=0, correct=2)


def main():
    check()
    inputs = [Path(__file__), MU, SPEC/'selection.json', SPEC/'protocol.json']
    gain = json.loads((SPEC/'selection.json').read_text())['personal_s42']['gain']
    subjects = np.repeat(np.arange(1, 10), 288)
    yi, probabilities, pair, alternatives = [], [], {a: [] for a in SPECTRA}, {a: [] for a in SPECTRA}
    replay_max = 0.
    for s in range(1, 10):
        stem = f'S{s:02d}'
        raw, ref, split, meas, cached = (DATA/f'BCIC_{stem}_E.mat', BASE/f'{stem}_original_s42_test.npz',
            BASE/f'{stem}_split.npz', SPEC/f'{stem}_measurement.npz', SPEC/f'{stem}_predictions.npz')
        inputs.extend((raw, ref, split, meas, cached))
        e = loadmat(raw, variable_names=['x_test', 'y_test'])
        y = e['y_test'].ravel().astype(int)
        c = covariance(e['x_test'][:, :, 124:562].astype(np.float32))
        with np.load(ref) as r, np.load(meas) as m, np.load(cached) as p, np.load(split) as idx:
            neural = r['probability']
            assert neural.shape == (288, 4) and np.isfinite(neural).all()
            np.testing.assert_array_equal(np.bincount(y), [72]*4)
            np.testing.assert_array_equal(r['labels'], y)
            np.testing.assert_array_equal(p['labels'], y)
            np.testing.assert_array_equal(neural, p['original_s42'])
            for k in ('training', 'validation'):
                np.testing.assert_array_equal(m[k], idx[k])
            for a in SPECTRA:
                sp = m[a+'_spectrum']
                d = pair_contrasts(c, m['basis'], sp)
                summed = np.zeros_like(neural, dtype=np.float64)
                for j, (lo, hi) in enumerate(PAIRS):
                    summed[:, lo] -= d[:, j] / 4
                    summed[:, hi] += d[:, j] / 4
                np.testing.assert_allclose(summed, spectral_score(c, m['basis'], sp), atol=1e-10, rtol=0)
                replay = revised_probability(neural, summed/float(m['scale']), gain)
                old = p[a+'_s42']
                replay_max = max(replay_max, float(np.abs(replay-old).max()))
                np.testing.assert_allclose(replay, old, atol=1e-12, rtol=0)
                alternatives[a].append(old.argmax(1))
                pair[a].append(d)
        probabilities.append(neural)
        yi.append(y)
    y, p = np.concatenate(yi), np.concatenate(probabilities)
    alternatives = {a: np.concatenate(v) for a, v in alternatives.items()}
    top, second = np.argsort(-p, axis=1, kind='stable')[:, :2].T
    wrong = top != y
    # 错例：真类对模型错选类；正确例：真类对模型第二名。正值支持真类。
    rival = np.where(wrong, top, second)
    unordered = np.sort(np.column_stack((y, rival)), axis=1)
    margins = {}
    for a, values in pair.items():
        d = np.concatenate(values)
        m = np.empty(len(y))
        for j, (lo, hi) in enumerate(PAIRS):
            mask = (unordered[:, 0] == lo) & (unordered[:, 1] == hi)
            m[mask] = np.where(y[mask] == hi, d[mask, j], -d[mask, j])
        margins[a] = m
    support = {a: v > 0 for a, v in margins.items()}
    oppose = {a: v < 0 for a, v in margins.items()}
    hand = y < 2
    mu = {}
    with np.load(MU) as m:
        np.testing.assert_array_equal(m['labels'], y[hand])
        np.testing.assert_array_equal(m['subjects'], subjects[hand])
        for a in MUS:
            mu[a] = np.full(len(y), -1)
            mu[a][hand] = m[a].argmax(1)
    hand_flip = wrong & hand & (top < 2)
    hand_top2 = (top < 2) & (second < 2)
    # 仅作对照：模型前二都是手类时由既有 μ 读出二选一；非手真类原本就错，换手也仍错。
    mu_changes = {a: changes(y, top, v, hand & hand_top2) for a, v in mu.items()}
    dirs = {}
    for t in range(4):
        for u in range(4):
            if t == u:
                continue
            mask = (y == t) & (top == u)
            dirs[f'{CLASSES[t]}->{CLASSES[u]}'] = dict(wrong=int(mask.sum()),
                spectrum_support=counts(mask, support), fixed_by_old_score={a: int((mask & (v == y)).sum()) for a,v in alternatives.items()})
    masks = {'all9': np.ones(len(y), dtype=bool), 'low4': np.isin(subjects, LOW), 'high5': ~np.isin(subjects, LOW),
             **{f'S{i:02d}': subjects == i for i in range(1,10)}}
    groups = {}
    for name, mask in masks.items():
        groups[name] = dict(trials=int(mask.sum()), baseline_wrong=int((mask & wrong).sum()),
            spectrum_support_on_wrong=counts(mask & wrong, support),
            spectrum_oppose_on_correct=counts(mask & ~wrong, oppose),
            old_spectrum_correction={a: changes(y, top, v, mask) for a,v in alternatives.items()},
            hand_wrong=int((mask & hand_flip).sum()), hand_wrong_top2=int((mask & hand_flip & hand_top2).sum()),
            mu_support_on_hand_wrong=counts(mask & hand_flip, {a: v == y for a,v in mu.items()}),
            mu_top2_switch_on_true_hand={a: changes(y, top, v, mask & hand & hand_top2) for a,v in mu.items()})
    results = dict(scope='Retrospective seed42 all9, official author438 noEA E288. True-class pair is diagnostic only. No E-based selection, no new fit.',
        existing_gain=gain, old_probability_replay_max_error=replay_max, classes=CLASSES, groups=groups, directed_confusions=dirs,
        true_hand_top2_replay=mu_changes, n_true_hand_with_both_hands_top2=int((hand & hand_top2).sum()),
        old_correction_spoiled_by_true_class={c:{a:int(((y==j)&~wrong&(v!=y)).sum()) for a,v in alternatives.items()}
                                             for j,c in enumerate(CLASSES)},
        source_sha256={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs})
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT/'results.json', results)
    with (OUT/'trials.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['subject', 'E_index0', 'true', 'base_top', 'base_second', 'rival',
                    *[a+'_margin' for a in SPECTRA], *[a+'_old_pred' for a in SPECTRA],
                    *['mu_'+a+'_pred' for a in MUS]])
        w.writerows(zip(subjects, np.tile(np.arange(288), 9), y, top, second, rival, *margins.values(),
                        *alternatives.values(), *mu.values()))
    for name in ('all9','low4','high5'):
        print(name, groups[name], flush=True)
    print('directed confusions', json.dumps(dirs), flush=True)
    print('replay max error', replay_max, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(42,), default=42)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        check()
        print('pair orientation, scale invariance, flat spectrum and win/loss checks passed')
    else:
        main()
