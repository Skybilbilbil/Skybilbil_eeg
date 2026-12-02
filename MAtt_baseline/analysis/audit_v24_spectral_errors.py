"""冻结同成员融合后重放谱分数，核对它在实际错例上支持谁。"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from audit_matched_personal_calibration import DATA, MEASURE, RES, ROOT, SPECTRA, SUBJECTS, files_hash
from exp_individual_ratio_spectrum import covariance, revised_probability, spectral_score

OUT = RES/'v24_spectral_errors'
MATCHED = RES/'matched_personal_calibration'


def counts(mask, support_pair, supports_all):
    return {'n': int(mask.sum()), 'supports_true_vs_base_top_or_rival': int((mask & (support_pair > 0)).sum()),
            'ties': int((mask & (support_pair == 0)).sum()),
            'true_ranked_first_strict': int((mask & supports_all).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, choices=[42])
    args = parser.parse_args()
    saved, freeze = MATCHED/'E_predictions.npz', MATCHED/'freeze.json'
    mats = [DATA/f'BCIC_{s}_E.mat' for s in SUBJECTS]
    measures = [MEASURE/f'{s}_measurement.npz' for s in SUBJECTS]
    paths = [saved, freeze, *mats, *measures, Path(__file__), Path(__file__).with_name('exp_individual_ratio_spectrum.py')]
    hashes = files_hash(paths)
    frozen = json.loads(freeze.read_text())
    assert frozen['seed'] == args.seed
    with np.load(saved) as z:
        ref = {k:z[k] for k in ('labels','baseline',*SPECTRA)}
    y, base = ref['labels'], ref['baseline']
    pred = base.argmax(1)
    i = np.arange(len(y))
    # 比较对象是未校正模型的最强假类，错例为原预测，正确试次为次优类。
    rival = np.where(np.eye(4, dtype=bool)[y],-np.inf,base).argmax(1)
    assert (pred != y).sum() == 921
    scores = {arm:[] for arm in SPECTRA}
    for k,(name,f,m) in enumerate(zip(SUBJECTS,mats,measures)):
        rows = slice(k*288,(k+1)*288)
        src = loadmat(f,variable_names=['x_test','y_test'])
        np.testing.assert_array_equal(src['y_test'].ravel(), y[rows])
        c = covariance(src['x_test'][:,:,124:562])
        with np.load(m) as d:
            for arm in SPECTRA:
                score = spectral_score(c,d['basis'],d[arm])/d['scale']
                scores[arm].append(score)
                gain = frozen['per_subject'][name]['arms'][arm]['gain']
                np.testing.assert_allclose(revised_probability(base[rows],score,gain),ref[arm][rows],atol=1e-12,rtol=1e-10)
    report, arrays = {}, {'labels':y,'rival':rival,'baseline_probability':base}
    for arm in SPECTRA:
        score = np.concatenate(scores[arm]); arms_ok = ref[arm].argmax(1) == y
        pair = score[i,y] - score[i,rival]
        any_best = score[i,y] > np.where(np.eye(4,dtype=bool)[y],-np.inf,score).max(1)
        baseline_ok = pred == y
        groups = {'all':np.ones(len(y),dtype=bool), 'baseline_wrong':~baseline_ok, 'baseline_right':baseline_ok,
                  'corrected':~baseline_ok & arms_ok, 'broken':baseline_ok & ~arms_ok}
        report[arm] = {g:counts(mask,pair,any_best) for g,mask in groups.items()}
        report[arm]['per_subject_baseline_wrong'] = {s:counts(groups['baseline_wrong'] & (i//288==k),pair,any_best)
                                                     for k,s in enumerate(SUBJECTS)}
        arrays[arm+'_score'] = score
        arrays[arm+'_margin_vs_base_rival'] = pair
    assert files_hash(paths)==hashes
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'trial_scores.npz').exists()
    np.savez_compressed(OUT/'trial_scores.npz',**arrays)
    result = {'seed':args.seed, 'n_E':len(y),'score_analysis':report,'source_sha256':hashes,
              'scope':'Replayed fixed shared five-arm outputs without fitting; covariance scores from released 438 point task interval without extra EA; largest baseline wrong-class probability as rival; E labels only for diagnostic counts.'}
    with (OUT/'results.json').open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
    for a,v in report.items():print(a,v['baseline_wrong'],v['corrected'],v['broken'])


if __name__=='__main__':
    main()
