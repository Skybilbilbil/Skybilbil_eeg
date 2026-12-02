"""复用另外两个已训练共享模型，检查个人M谱适配的种子敏感度。"""
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat

from exp_shared_spectrum_adapter import (
    OUT as FIRST, PARENT, ROOT, DATA, BASE, SUBJECTS, ARMS, GAINS,
    load_T, digest, write_json, covariance, spectral_score, revised_probability, loss, compare,
)
from exp_shared_material_adapter import base_prediction, build_matt_model, WIN, STEP, ARGS

OUT = ROOT / 'MAtt_baseline/results/shared_spectrum_seed_check'
SEEDS = (2024, 7)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'selection.json').exists(), '复核选择已存在，请先检查现有结果'
    first_spec = json.loads((FIRST / 'protocol.json').read_text())
    for name, expected in first_spec['source_sha256'].items():
        assert digest(ROOT / name) == expected, name
    training_records = json.loads((BASE / 'optimizer_projection.json').read_text())['training']
    chosen = {str(seed): min(training_records, key=lambda a: training_records[a][str(seed)]['val_loss']) for seed in SEEDS}
    protocol = {'date': '2026-11-17', 'seeds': [42, *SEEDS], 'subjects': SUBJECTS,
        'base_arms_selected_by_T_CE': chosen, 'material': 'exact frozen seed42 personal spectra/bases and all controls',
        'data_split': 'same shared2203train/389validation and transductive EA, E288/person',
        'gain': 'same0/.25/.5/1/2, each seed/person/condition TvalCE, numerical ties1e-7 favor smaller',
        'new_neural_training': 0, 'seed42': 'reuse first pilot predictions exactly',
        'selection': 'freeze all72 new gain choices before evaluating either additional seed on E',
        'statistics': 'average each persons accuracy across three seeds, then exact nine-person signflip Holm4',
        'scope': 'exploratory robustness check after seed42 E, historical E reused; seeds share trials',
        'source_sha256': {str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__),
                             Path(__file__).with_name('exp_shared_spectrum_adapter.py'),
                             Path(__file__).with_name('exp_shared_material_adapter.py'))}}
    write_json(OUT / 'protocol.json', protocol)
    inputs = [FIRST / 'selection.json', FIRST / 'protocol.json', BASE / 'split.npz']
    cache = {}
    for subject in SUBJECTS:
        measured_path = FIRST / f'S{subject:02d}_measurement.npz'
        calibration_path = PARENT / f'S{subject:02d}_calibration.npz'
        measured, calibration = dict(np.load(measured_path)), dict(np.load(calibration_path))
        values, labels = load_T(subject)
        cov = covariance(values[..., 124:562])
        scores = {arm:spectral_score(cov, measured['basis'], measured[arm]) / measured['scale'] for arm in ARMS}
        cache[subject] = {'values': values, 'labels': labels, 'measurement': measured, 'scores': scores,
                          'validation': measured['validation'], 'ea': measured['ea']}
        inputs.extend([measured_path, calibration_path, FIRST / f'S{subject:02d}_predictions.npz',
                       DATA / f'BCIC_S{subject:02d}_T.mat', DATA / f'BCIC_S{subject:02d}_E.mat'])
    selection, baseline_error = {}, 0.
    models = {}
    split = np.load(BASE / 'split.npz')
    for seed in SEEDS:
        arm = chosen[str(seed)]
        checkpoint = BASE / f'{arm}_s{seed}.pt'
        reference_path = BASE / f'{arm}_s{seed}_val.npy'
        reference = np.load(reference_path)
        inputs.extend([checkpoint, reference_path])
        model = build_matt_model(WIN, STEP, ARGS).cuda().eval()
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
        models[seed] = model
        for subject, item in cache.items():
            validation, labels = item['validation'], item['labels']
            baseline = base_prediction(model, item['values'][validation], item['ea'])
            expected = reference[split['val_index'] // 288 == subject - 1]
            baseline_error = max(baseline_error, float(np.abs(baseline - expected).max()))
            np.testing.assert_allclose(baseline, expected, atol=2e-6, rtol=2e-6)
            for condition in ARMS:
                scores = item['scores'][condition][validation]
                curve = {str(g):loss(revised_probability(baseline, scores, g), labels[validation]) for g in GAINS}
                minimum = min(curve.values())
                gain = next(g for g in GAINS if curve[str(g)] <= minimum + 1e-7)
                tag = f'S{subject:02d}_{condition}_s{seed}'
                selection[tag] = {'gain':gain, 'val_loss':curve[str(gain)], 'curve':curve}
                np.save(OUT / f'{tag}_validation.npy', revised_probability(baseline, scores, gain))
        print('seed', seed, 'all T choices ready', flush=True)
    write_json(OUT / 'selection.json', selection)
    assert len(selection) == 72
    inputs.append(OUT / 'selection.json')
    inputs.extend(sorted(OUT.glob('*_validation.npy')))
    frozen = {str(p.relative_to(ROOT)):digest(p) for p in inputs}
    write_json(OUT / 'input_sha256.json', frozen)
    outputs = {seed:{arm:[] for arm in ('baseline', *ARMS)} for seed in (42, *SEEDS)}
    all_labels, replay_error = [], 0.
    for subject, item in cache.items():
        data = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat', variable_names=['x_test', 'y_test'])
        values, labels = data['x_test'].astype(np.float64), data['y_test'].reshape(-1).astype(np.int64)
        np.testing.assert_array_equal(np.bincount(labels), [72] * 4)
        earlier = np.load(FIRST / f'S{subject:02d}_predictions.npz')
        for arm in outputs[42]:
            outputs[42][arm].append(earlier[arm])
        cov = covariance(values[..., 124:562])
        measured = item['measurement']
        for seed in SEEDS:
            baseline = base_prediction(models[seed], values, item['ea'])
            baseline_T = base_prediction(models[seed], item['values'][item['validation']], item['ea'])
            outputs[seed]['baseline'].append(baseline)
            payload = {'baseline':baseline, 'labels':labels}
            for arm in ARMS:
                gain = selection[f'S{subject:02d}_{arm}_s{seed}']['gain']
                score = spectral_score(cov, measured['basis'], measured[arm]) / measured['scale']
                probability = revised_probability(baseline, score, gain)
                outputs[seed][arm].append(probability)
                payload[arm] = probability
                replay = revised_probability(baseline_T, item['scores'][arm][item['validation']], gain)
                expected = np.load(OUT / f'S{subject:02d}_{arm}_s{seed}_validation.npy')
                replay_error = max(replay_error, float(np.abs(replay - expected).max()))
                np.testing.assert_allclose(replay, expected, atol=2e-6, rtol=2e-6)
                assert np.isfinite(probability).all()
                np.testing.assert_allclose(probability.sum(1), 1, atol=1e-6)
            np.savez(OUT / f'S{subject:02d}_s{seed}_predictions.npz', **payload)
        all_labels.append(labels)
    labels = np.concatenate(all_labels)
    per_seed = {str(seed):compare({a:np.concatenate(p) for a,p in rows.items()}, labels) for seed,rows in outputs.items()}
    first = json.loads((FIRST / 'shared_spectrum_adapter.json').read_text())['retuned']
    assert per_seed['42'] == first
    averaged = {}
    for arm in ('baseline', *ARMS):
        rows = [per_seed[str(seed)]['methods'][arm] for seed in (42, *SEEDS)]
        averaged[arm] = {key:float(np.mean([r[key] for r in rows])) for key in ('accuracy','low4','high5')}
        averaged[arm]['per_subject'] = {f'S{s:02d}':float(np.mean([r['per_subject'][f'S{s:02d}'] for r in rows])) for s in SUBJECTS}
    comparisons = {}
    signs = np.array(list(itertools.product((-1., 1.), repeat=9)))
    for arm in ('baseline','pooled','donor','flat'):
        difference = np.array([averaged['personal']['per_subject'][f'S{s:02d}']-averaged[arm]['per_subject'][f'S{s:02d}'] for s in SUBJECTS])
        p = float((np.abs((signs*difference).mean(1)) >= abs(difference.mean())-1e-12).mean())
        comparisons[arm] = {'delta_pp':100*float(difference.mean()), 'subject_delta_pp':(100*difference).tolist(),
                            'subject_signflip_p':p}
    previous = 0.
    for rank, arm in enumerate(sorted(comparisons,key=lambda a:comparisons[a]['subject_signflip_p'])):
        previous = max(previous,min(1.,(4-rank)*comparisons[arm]['subject_signflip_p']))
        comparisons[arm]['subject_Holm4_p'] = previous
    result = {'protocol':protocol,'per_seed':per_seed,'mean_accuracy_over_seeds':averaged,'comparisons_of_person_means':comparisons}
    write_json(OUT / 'shared_spectrum_seed_check.json', result)
    for name,expected in frozen.items():
        assert digest(ROOT/name) == expected,name
    write_json(OUT / 'verification.json', {'new_T_gain_choices':72,'seed42_outputs_reused_exactly':True,
        'baseline_val_max_error':baseline_error,'reloaded_val_prediction_max_error':replay_error,
        'all_frozen_input_hashes_unchanged':True,'new_neural_training':0,
        'statistics_unit':'9 person means across three seeds, same E trials not counted as independent replications'})
    print(json.dumps({'mean':averaged,'comparisons':comparisons},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
