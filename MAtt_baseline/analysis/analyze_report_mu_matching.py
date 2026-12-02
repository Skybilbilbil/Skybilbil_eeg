"""用冻结的T训练mu先验检验九人跨日个人匹配，统计独立于MAtt修正增益。"""
import itertools
import json

import numpy as np
import torch
from scipy.io import loadmat
from scipy.special import expit

from exp_report_mu_prior import OUT, DATA, BASELINES, CONDITIONS, SUBJECTS, mu_features, paired, write_json


def main():
    main_result = json.loads((OUT / 'report_mu_prior.json').read_text(encoding='utf-8'))
    predictions = {condition: [] for condition in CONDITIONS}
    per_subject = {condition: {} for condition in CONDITIONS}
    labels_all, identities = [], []
    base_selection = json.loads((BASELINES / 'selection.json').read_text(encoding='utf-8'))
    neural_correct = 0
    for subject in SUBJECTS:
        source = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat')
        values = source['x_test'][:, :, 124:562].astype(np.float32)
        labels = source['y_test'].reshape(-1).astype(np.int64)
        mask = labels < 2
        labels_all.append(labels[mask])
        identities.append(np.full(mask.sum(), subject))
        seed = base_selection[f'S{subject:02d}_original'].split('_s')[-1]
        neural = np.load(BASELINES / f'S{subject:02d}_original_s{seed}_test.npz')['probability']
        neural_correct += int((neural[mask, :2].argmax(1) == labels[mask]).sum())
        for condition in CONDITIONS:
            payload = torch.load(OUT / f'S{subject:02d}_hand_pair_{condition}_s42_bundle.pt',
                                 weights_only=True, map_location='cpu')
            features = mu_features(values, payload['peak'])
            standardized = (features - payload['mean'].numpy()) / payload['scale'].numpy()
            score = standardized @ payload['coefficient'].numpy().T + payload['intercept'].numpy()
            right_probability = expit(score[mask, 0])
            probability = np.column_stack([1 - right_probability, right_probability])
            predictions[condition].append(probability)
            per_subject[condition][f'S{subject:02d}'] = float((probability.argmax(1) == labels[mask]).mean())
    labels = np.concatenate(labels_all)
    identities = np.concatenate(identities)
    probabilities = {condition: np.concatenate(values) for condition, values in predictions.items()}
    result = {
        'scope': 'all9 T-to-E mu hand-pair profile discrimination; 144 hand trials/person, 1296 total',
        'note': 'profile classifiers fit on T training only; no MAtt prediction or selected correction gain in this diagnostic',
        'per_subject': per_subject, 'accuracy': {}, 'matching_controls': {},
        'original_matt_hand_conditional_accuracy': neural_correct / len(labels),
    }
    for condition, probability in probabilities.items():
        result['accuracy'][condition] = float((probability.argmax(1) == labels).mean())
        np.testing.assert_allclose(result['accuracy'][condition],
                                   main_result['mu_hand_crosssession'][condition]['accuracy'], atol=1e-12)
    for control in CONDITIONS[1:]:
        trial_pair = paired(probabilities[control], probabilities['matched'], labels)
        differences = np.array([per_subject['matched'][f'S{subject:02d}'] - per_subject[control][f'S{subject:02d}']
                                for subject in SUBJECTS])
        signs = np.array(list(itertools.product((-1, 1), repeat=9)))
        null = (signs * differences).mean(1)
        p_value = float((np.abs(null) >= abs(differences.mean()) - 1e-12).mean())
        result['matching_controls'][control] = {
            'matched_minus_control': trial_pair,
            'per_subject_delta_pp': {f'S{subject:02d}': float(value * 100)
                                     for subject, value in zip(SUBJECTS, differences)},
            'subject_signflip_two_sided_p': p_value,
            'mean_delta_pp_excluding_each_subject': {
                f'S{subject:02d}': float(np.delete(differences, index).mean() * 100)
                for index, subject in enumerate(SUBJECTS)},
            'statistical_scope': 'exploratory trial pairing and nine-subject sign flip; unadjusted p values',
        }
    ordered = sorted(CONDITIONS[1:], key=lambda condition: result['matching_controls'][condition]['subject_signflip_two_sided_p'])
    adjusted = 0.0
    for rank, condition in enumerate(ordered):
        raw_p = result['matching_controls'][condition]['subject_signflip_two_sided_p']
        adjusted = max(adjusted, (len(ordered) - rank) * raw_p)
        result['matching_controls'][condition]['subject_signflip_holm_p'] = min(1.0, adjusted)
    np.savez(OUT / 'mu_hand_predictions.npz', labels=labels, subjects=identities, **probabilities)
    write_json(OUT / 'mu_profile_matching.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
