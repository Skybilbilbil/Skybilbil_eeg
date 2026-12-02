"""把第 4 章同定义的四类方向送入第 5 章固定双分支，检验材料的额外作用。"""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import logsumexp, softmax
import torch

from analyze_four_class_feature_geometry import extract, fit_templates
from audit_common_personal_closure import RES, SUBJECTS, changes, normalize, predictions_metrics
from audit_sensor_band_contrasts import BANDS, WINDOW, band_log_power, relative, spectra
from exp_mixopt_d12 import DATA, ROOT, apply_ea_to_numpy, compute_ea_matrix_from_numpy
from reproduce_shared_fusion import classic_features, model_for

OUT = RES / 'v24_same_feature_calibration'
ARMS = ('own', 'other8', 'donor')
GAINS = (0., .25, .5, 1., 2.)
VIEWS = {'sensor': ('mu', 'beta'), 'e2r': ('e2r',)}
PEOPLE = np.repeat(np.arange(9), 288)


def dump(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write(chr(10))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_features(raw, aligned, model):
    frozen, deep12 = extract(model, aligned)
    f, p = spectra(raw[:, :, WINDOW[0]:WINDOW[1]])
    sensor = {band: relative(band_log_power(f, p, lo, hi)) for band, lo, hi in BANDS}
    return {'e2r': frozen['e2r'], **sensor}, deep12


def fit_feature(x, y, train):
    own, *_ = fit_templates(x, y, PEOPLE, train)
    directions = dict(zip(ARMS, map(normalize, (own, (own.sum(0)-own)/8, np.roll(own, -1, axis=0)))))
    rows = [train[PEOPLE[train] == s] for s in range(9)]
    centers = np.stack([x[r].mean(0) for r in rows])
    # 同一人同一表示的三个臂共用 T-fit 的分数尺度；每个臂的四个方向也同为单位 RMS。
    scales = np.array([np.sqrt(np.mean([(np.square((x[r]-centers[s]) @ d[s].T)).mean()
                                        for d in directions.values()])) for s, r in enumerate(rows)])
    assert np.all(scales > 0)
    return own, centers, directions, scales


def make_scores(features, parameters, rows):
    people = PEOPLE[rows]
    out = {}
    for name, (_, center, directions, scales) in parameters.items():
        x = features[name][rows] - center[people]
        out[name] = {arm: np.einsum('nd,ncd->nc', x, directions[arm][people])/scales[people, None] for arm in ARMS}
    return {f'{view}_{arm}': np.mean([out[n][arm] for n in names], axis=0)
            for view, names in VIEWS.items() for arm in ARMS}


def choose(base, scores, y):
    losses = []
    for g in GAINS:
        logits = base + g*scores
        losses.append(float((logsumexp(logits, axis=1) - logits[np.arange(len(y)), y]).mean()))
    j = next(i for i, loss in enumerate(losses) if loss <= min(losses)+1e-7)
    return {'gain': GAINS[j], 'T_validation_nll': dict(zip(GAINS, losses))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True, choices=[42])
    seed = parser.parse_args().seed
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    assert not any((OUT / s).exists() for s in ('freeze.json','results.json','trial_predictions.npz'))
    model_root = RES/'reproducible_shared_fusion'
    bundle_path = model_root/'shared_bundle_s42.pt'
    original = RES/'matched_personal_calibration/E_predictions.npz'
    strict = RES/'common_personal_closure/strict_fusion.json'
    sensor = RES/'sensor_band_contrasts/class_maps.npz'
    cached = [RES/n/f'pred_{seed}.npz' for n in ('mixopt_d12','mixopt_d18pred')]
    mats = [(DATA/f'BCIC_{s}_T.mat',DATA/f'BCIC_{s}_E.mat') for s in SUBJECTS]
    scripts = [Path(__file__), *[Path(__file__).with_name(n+'.py') for n in (
        'analyze_four_class_feature_geometry','audit_sensor_band_contrasts','audit_common_personal_closure',
        'reproduce_shared_fusion','exp_mixopt_d12')], ROOT/'preprocess/alignment.py',
        ROOT/'MAtt_baseline/utils/functions.py', *sorted((ROOT/'MAtt_baseline/mAtt').glob('*.py'))]
    sources = [bundle_path, model_root/'results.json', model_root/'E_predictions.npz',
               sensor, original, strict, *cached, *scripts, *(m for pair in mats for m in pair)]
    hashes = {str(p.resolve().relative_to(ROOT)): sha(p) for p in sources}
    assert sha(bundle_path) == json.loads((model_root/'results.json').read_text())['bundle_sha256']
    ref = json.loads(strict.read_text())
    bundle = torch.load(bundle_path, map_location='cpu', weights_only=True)
    w = bundle['weight']
    assert bundle['seed'] == seed and w == ref['T_selected_deep_weight'] == .7
    model = model_for(12, 'cpu').eval()
    model.load_state_dict(bundle['deep'][12])
    model.requires_grad_(False)
    order = np.random.default_rng(seed).permutation(2592)
    va, tr = order[:388], order[388:]
    raw_t, raw_e, aln_t, aln_e, yt = [], [], [], [], []
    for tp, ep in mats:
        t = loadmat(tp, variable_names=['x_train','y_train'])
        e = loadmat(ep, variable_names=['x_test'])['x_test']
        raw_t.append(t['x_train']); raw_e.append(e); yt.append(t['y_train'].ravel().astype(int))
        x = np.concatenate((t['x_train'], e)).astype(np.float64)
        aligned = apply_ea_to_numpy(x, compute_ea_matrix_from_numpy(x))
        aln_t.append(aligned[:288]); aln_e.append(aligned[288:])
    yt = np.concatenate(yt)

    def p_classic(aligned):
        mean, scale, coef, intercept = (bundle[k].numpy() for k in ('mean','scale','coef','intercept'))
        return softmax(((classic_features(aligned)-mean)/scale) @ coef.T + intercept, axis=1)

    ft, d12_t = get_features(np.concatenate(raw_t), aln_t, model)
    params = {name:fit_feature(x, yt, tr) for name,x in ft.items()}
    with np.load(sensor) as m:
        np.testing.assert_array_equal(m['training'], tr)
        np.testing.assert_array_equal(m['validation'], va)
        np.testing.assert_array_equal(m['labels_T'].ravel(), yt)
        for name in ('mu','beta'):
            np.testing.assert_allclose(params[name][0], np.stack([m[f'{name}_T_{s}'] for s in SUBJECTS]), atol=1e-10)
    val_deep = []
    for source in cached:
        with np.load(source) as m:
            np.testing.assert_array_equal(m['yva'], yt[va])
            val_deep.append(m['p_d_va'].astype(float))
    np.testing.assert_allclose(d12_t[va], val_deep[0], atol=1e-4, rtol=1e-4)
    pv = w*np.mean(val_deep,axis=0)+(1-w)*p_classic(np.concatenate(aln_t)[va])
    assert int((pv.argmax(1)==yt[va]).sum()) == ref['validation_correct_count']['0.70']
    scores_val = make_scores(ft, params, va)
    gains = {key:{s:choose(np.log(np.maximum(pv[mask], 1e-15)), q[mask], yt[va[mask]])
                  for i,s in enumerate(SUBJECTS) for mask in [PEOPLE[va]==i]}
             for key,q in scores_val.items()}
    dump(OUT/'freeze.json', {'seed':seed, 'fit_count':len(tr), 'validation_count':len(va), 'weight':w,
        'gain_grid':GAINS, 'gains':gains, 'fixed_before_E_labels':True,
        'projection':'Same class contrasts and recipient T centering as chapter 4, re-estimated on strict 2204 T fold. Each view uses a scale shared by all arms; sensor averages standardized mu and beta scores. E2R from the frozen d12 member of the strict fusion.',
        'scope':'T labels only for fitting and NLL gain choice; T+E unlabeled EA for base and E2R; direct sensor uses no extra EA. All template arms use the same recipient T mean. Donor = next person in fixed circular order.',
        'source_sha256':hashes})
    freeze = sha(OUT/'freeze.json')
    print('T frozen:', len(tr), len(va), 'correct', int((pv.argmax(1)==yt[va]).sum()), flush=True)

    fe, d12_e = get_features(np.concatenate(raw_e), aln_e, model)
    ye = np.concatenate([loadmat(ep,variable_names=['y_test'])['y_test'].ravel().astype(int) for _,ep in mats])
    e_deep = []
    for source in cached:
        with np.load(source) as m:
            np.testing.assert_array_equal(m['yte'], ye)
            np.testing.assert_array_equal(m['sb'], PEOPLE)
            e_deep.append(m['p_deep'].astype(float))
    np.testing.assert_allclose(d12_e, e_deep[0], atol=1e-4, rtol=1e-4)
    classic, deep = p_classic(np.concatenate(aln_e)), np.mean(e_deep,axis=0)
    base = w*deep+(1-w)*classic
    np.testing.assert_equal(predictions_metrics({'classic':classic,'deep':deep,'fused':base}, ye), ref['E'])
    with np.load(original) as m:
        np.testing.assert_array_equal(m['labels'], ye)
        np.testing.assert_allclose(base, m['baseline'], atol=1e-10)
    with np.load(model_root/'E_predictions.npz') as m:
        np.testing.assert_array_equal(m['labels'], ye)
        np.testing.assert_array_equal(m['fusion'].argmax(1), base.argmax(1))
    scores = make_scores(fe, params, np.arange(len(ye)))
    predictions = {'baseline':base}
    for k,q in scores.items():
        g = np.repeat([gains[k][s]['gain'] for s in SUBJECTS],288)
        predictions[k] = softmax(np.log(np.maximum(base,1e-15)) + g[:,None]*q, axis=1)
        np.testing.assert_array_equal(predictions[k][g==0].argmax(1),base[g==0].argmax(1))
    methods = predictions_metrics(predictions, ye)
    probes = predictions_metrics({k:softmax(p,axis=1) for k,p in scores.items()}, ye)
    pair = {}
    signs = np.array(list(product((-1, 1), repeat=9)))
    for view in VIEWS:
        arm = view+'_own'
        for other in ('baseline',view+'_other8', view+'_donor'):
            row = changes(predictions[arm],predictions[other],ye)
            counts = np.array(list(row['per_subject_net'].values()))
            row['subjects_up_down_tie'] = [int((counts>0).sum()),int((counts<0).sum()),int((counts==0).sum())]
            row['p_subject_exact_flip'] = float((np.abs(signs@counts)>=abs(counts.sum())).mean())
            pair[f'{arm}_vs_{other}'] = row
    p = 0.
    for i,row in enumerate(sorted(pair.values(),key=lambda x:x['p_subject_exact_flip'])):
        p = max(p,min(1.,(len(pair)-i)*row['p_subject_exact_flip']))
        row['p_Holm6'] = p
    # 同试次把两个分支正确性分组，纳入两支均错但融合找到第三类的情况。
    classic_ok, deep_ok, fusion_ok = (z.argmax(1)==ye for z in (classic,deep,base))
    fusion = {}
    for name, mask in (('both_right',classic_ok&deep_ok),('only_classic',classic_ok&~deep_ok),
                       ('only_deep',~classic_ok&deep_ok),('neither',~classic_ok&~deep_ok)):
        fusion[name] = {'n':int(mask.sum()), 'fusion_correct':int((mask&fusion_ok).sum())}
    assert sum(v['n'] for v in fusion.values())==len(ye)
    assert sum(v['fusion_correct'] for v in fusion.values())==methods['baseline']['correct']
    assert {key:sha(ROOT/key) for key in hashes} == hashes and sha(OUT/'freeze.json')==freeze
    np.savez_compressed(OUT/'trial_predictions.npz', labels=ye, subject=PEOPLE,
                        trial_in_session=np.tile(np.arange(288),9), **predictions,
                        **{k+'_score':p for k,p in scores.items()}, classic=classic, deep=deep)
    dump(OUT/'results.json', {'seed':seed,'extra_deep_training':0,'extra_classic_fits':0,'n_E':len(ye),
        'freeze_sha256':freeze,'E_adjusted':methods,'E_probes':probes,'comparisons':pair,'fusion_agreement':fusion,
        'scope':'Seen九人、T→E、历史E复用。调整结果仅针对固定加分算子；分支同试次对照不识别时间分窗本身的独立作用。'})
    print('E probe %', {k:round(100*v['accuracy'],4) for k,v in probes.items()})
    print('E corrected %', {k:round(100*v['accuracy'],4) for k,v in methods.items()})
    for k,v in pair.items(): print(k, v['wins'], v['losses'], v['subjects_up_down_tie'],v['p_Holm6'])
    print('Fusion error complement:', fusion)


if __name__ == '__main__':
    main()
