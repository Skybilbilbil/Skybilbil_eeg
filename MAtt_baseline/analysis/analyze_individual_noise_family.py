"""九人噪声预算对照的固定等权族，所有成员均由T验证选轮次。"""
import itertools
import json

import numpy as np

from exp_individual_noise_shrink import (
    OUT, BASELINES, SUBJECTS, SEEDS, ARMS, score, paired, write_json,
)
from exp_individual_csp_init import load_training


def main():
    selection = json.loads((OUT / 'selection.json').read_text(encoding='utf-8'))
    assert len(selection) == 27
    families = {arm: [] for arm in ('original', *ARMS)}
    validation = {arm: [] for arm in ('original', *ARMS)}
    labels_all, validation_labels = [], []
    for subject in SUBJECTS:
        per_seed = [np.load(OUT / f'S{subject:02d}_s{seed}_test.npz') for seed in SEEDS]
        labels = per_seed[0]['labels']
        assert labels.shape == (288,)
        labels_all.append(labels)
        split = np.load(BASELINES / f'S{subject:02d}_split.npz')
        _, training_labels, _, _ = load_training(subject)
        validation_labels.append(training_labels[split['validation']])
        for arm in families:
            families[arm].append(np.mean([values[arm] for values in per_seed], axis=0))
            folder = BASELINES if arm == 'original' else OUT
            validation[arm].append(np.mean([
                np.load(folder / f'S{subject:02d}_{arm}_s{seed}_validation.npy') for seed in SEEDS
            ], axis=0))
    labels = np.concatenate(labels_all)
    validation_labels = np.concatenate(validation_labels)
    identities = np.repeat(SUBJECTS, 288)
    val_identities = np.repeat(SUBJECTS, 36)
    probabilities = {arm: np.concatenate(values) for arm, values in families.items()}
    val_probability = {arm: np.concatenate(values) for arm, values in validation.items()}
    result = {
        'scope': 'all9 fixed equal-weight families, exploratory E; each trial has one aggregated prediction',
        'family3': {}, 'mixed6': {}, 'individual_vs_controls': {},
        'recipe': 'each arm averages seeds42/2024/7; mixed6 averages original-family3 and shrink-family3 at .5 each',
        'cost': 'family3 contains3 models; mixed6 contains6; personal/global/donor comparisons within each size use equal model counts',
    }
    for arm, probability in probabilities.items():
        row = score(probability, labels, identities)
        row['paired_vs_original_family3'] = paired(probabilities['original'], probability, labels)
        row['T_validation'] = score(val_probability[arm], validation_labels, val_identities)
        result['family3'][arm] = row
    mixed = {arm: 0.5 * probabilities['original'] + 0.5 * probabilities[arm] for arm in ARMS}
    for arm, probability in mixed.items():
        row = score(probability, labels, identities)
        row['paired_vs_original_family3'] = paired(probabilities['original'], probability, labels)
        row['T_validation'] = score(0.5 * val_probability['original'] + 0.5 * val_probability[arm],
                                     validation_labels, val_identities)
        result['mixed6'][arm] = row
    for size, collection in [('family3', probabilities), ('mixed6', mixed)]:
        result['individual_vs_controls'][size] = {
            arm: paired(collection[arm], collection['individual'], labels) for arm in ('cohort_mean', 'donor')}
    single = json.loads((OUT / 'individual_noise_shrink.json').read_text(encoding='utf-8'))
    tests = {}
    signs = np.array(list(itertools.product((-1, 1), repeat=9)))
    for scope in ('validation_selected', 'family3', 'mixed6'):
        rows = single[scope] if scope == 'validation_selected' else result[scope]
        reference = result['family3']['original'] if scope == 'mixed6' else rows['original']
        for control in ('original', 'cohort_mean', 'donor'):
            control_row = reference if control == 'original' else rows[control]
            differences = np.array([rows['individual']['per_subject'][f'S{subject:02d}']
                                    - control_row['per_subject'][f'S{subject:02d}'] for subject in SUBJECTS])
            null = (signs * differences).mean(1)
            tests[f'{scope}_vs_{control}'] = {
                'mean_delta_pp': float(differences.mean() * 100),
                'per_subject_delta_pp': (differences * 100).tolist(),
                'subject_signflip_two_sided_p': float((np.abs(null) >= abs(differences.mean()) - 1e-12).mean()),
                'mean_delta_pp_excluding_each_subject': [float(np.delete(differences, index).mean() * 100)
                                                        for index in range(9)],
            }
    adjusted = 0.0
    for rank, name in enumerate(sorted(tests, key=lambda name: tests[name]['subject_signflip_two_sided_p'])):
        adjusted = max(adjusted, min(1.0, (len(tests) - rank) * tests[name]['subject_signflip_two_sided_p']))
        tests[name]['holm_p_over_nine_comparisons'] = adjusted
    result['subject_paired_tests'] = tests
    result['subject_test_scope'] = 'exploratory paired nine-subject sign flips, Holm over three scopes times three controls'
    np.savez(OUT / 'family_predictions.npz', labels=labels, subjects=identities,
             **{f'{arm}3': values for arm, values in probabilities.items()},
             **{f'{arm}6': values for arm, values in mixed.items()})
    write_json(OUT / 'individual_noise_family.json', result)
    print(json.dumps({size: {arm: {'accuracy': row['accuracy'], 'paired': row['paired_vs_original_family3']}
                             for arm, row in result[size].items()} for size in ('family3', 'mixed6')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
