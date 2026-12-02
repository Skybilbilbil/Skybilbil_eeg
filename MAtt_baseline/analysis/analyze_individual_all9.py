"""汇总九人逐人 MAtt 对照，包含逐人最好、同 seed 与 T 验证选择三种读数。"""
import json

import numpy as np
from scipy.stats import binomtest

from exp_individual_csp_init import OUT, ROOT, SUBJECTS, SEEDS, paired, write_json

BAND = ROOT / 'MAtt_baseline' / 'results' / 'individual_band_spatial'
LOW = {2, 4, 5, 6}
PRIMARY = ('original', 'csp_init', 'full_covariance', 'band_spatial')
METHODS = {
    'original': (OUT, 'S{subject:02d}_original_s{seed}_test.npz', 'probability'),
    'csp_init': (OUT, 'S{subject:02d}_individual_csp_s{seed}_test.npz', 'probability'),
    'shuffled_init': (OUT, 'S{subject:02d}_shuffled_csp_s{seed}_test.npz', 'probability'),
    'full_covariance': (OUT, 'S{subject:02d}_bypass_s{seed}_test.npz', 'full_covariance'),
    'full_fixed': (OUT, 'S{subject:02d}_bypass_s{seed}_test.npz', 'full_fixed'),
    'power_covariance': (OUT, 'S{subject:02d}_bypass_s{seed}_test.npz', 'channel_power'),
    'full_only': (OUT, 'S{subject:02d}_bypass_s{seed}_test.npz', 'spatial_only'),
    'band_spatial': (BAND, 'S{subject:02d}_s{seed}_test.npz', 'individual_csp'),
    'band_fixed': (BAND, 'S{subject:02d}_s{seed}_test.npz', 'fixed_weight'),
    'band_shuffled': (BAND, 'S{subject:02d}_s{seed}_test.npz', 'shuffled_csp'),
    'band_power': (BAND, 'S{subject:02d}_s{seed}_test.npz', 'channel_power'),
    'band_only': (BAND, 'S{subject:02d}_s{seed}_test.npz', 'spatial_only'),
}


def scores(probability, labels, identities):
    correct = probability.argmax(1) == labels
    per_subject = {f'S{subject:02d}': float(correct[identities == subject].mean()) for subject in SUBJECTS}
    accuracy = float(correct.mean())
    return {'accuracy': accuracy, 'kappa': (accuracy - 0.25) / 0.75,
            'low4': float(correct[np.isin(identities, sorted(LOW))].mean()),
            'high5': float(correct[~np.isin(identities, sorted(LOW))].mean()),
            'per_subject': per_subject}


def paired_counts(reference, actual, labels):
    first, second = reference.argmax(1) == labels, actual.argmax(1) == labels
    wins, losses = int((second & ~first).sum()), int((first & ~second).sum())
    return {'delta_pp': float((second.astype(float) - first).mean() * 100),
            'wins': wins, 'losses': losses,
            'mcnemar_p': float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0}


def main():
    assert SUBJECTS == tuple(range(1, 10)), '九人汇总要求 S01 至 S09 全覆盖'
    selections = json.loads((OUT / 'selection.json').read_text(encoding='utf-8'))
    assert len(selections) == 27, '等待九人三臂的 T 验证选择完成'
    spatial_selection = json.loads((OUT / 'spatial_selection.json').read_text(encoding='utf-8'))
    band_selection = json.loads((BAND / 'selection.json').read_text(encoding='utf-8'))
    assert len(spatial_selection['runs']) == 54
    assert len(band_selection['runs']) == 81
    labels_by_subject = {}
    predictions = {method: {} for method in METHODS}
    for method, (folder, template, key) in METHODS.items():
        for seed in SEEDS:
            for subject in SUBJECTS:
                data = np.load(folder / template.format(subject=subject, seed=seed))
                probability, labels = data[key], data['labels']
                assert probability.shape == (288, 4) and labels.shape == (288,)
                assert np.isfinite(probability).all()
                np.testing.assert_allclose(probability.sum(1), 1, atol=1e-6)
                if subject in labels_by_subject:
                    np.testing.assert_array_equal(labels, labels_by_subject[subject])
                labels_by_subject[subject] = labels
                predictions[method][(subject, seed)] = probability
    labels = np.concatenate([labels_by_subject[subject] for subject in SUBJECTS])
    identities = np.repeat(SUBJECTS, 288)
    result = {
        'scope': 'all9 exploratory per-subject MAtt, official128Hz author438point, training252/validation36/E288',
        'subjects': SUBJECTS, 'seeds': SEEDS, 'test_trials_per_seed': len(labels),
        'groups': {'low4': sorted(LOW), 'high5': sorted(set(SUBJECTS) - LOW)},
        'selection_notes': {
            'best_of_three_per_subject': 'retrospective max E accuracy for each individual model; descriptive, no paired inference',
            'best_common_seed': 'one training seed for the entire nine-person set, selected by E overall; descriptive',
            'validation_selected': 'initialization arms choose seed by own T validation NLL; bypasses reuse original validation-selected seed',
            'statistics': 'same E trials paired, seeds reported separately; p values exploratory and unadjusted',
            'history': 'three-person pilot inspected before six-person completion; all E historically explored',
        },
        'same_seed': {}, 'best_common_seed': {}, 'best_of_three_per_subject': {},
        'validation_selected': {},
    }
    selected_predictions = {}
    for method in METHODS:
        result['same_seed'][method] = {}
        for seed in SEEDS:
            probability = np.concatenate([predictions[method][(subject, seed)] for subject in SUBJECTS])
            reference = np.concatenate([predictions['original'][(subject, seed)] for subject in SUBJECTS])
            row = scores(probability, labels, identities)
            row['paired_vs_original'] = paired_counts(reference, probability, labels)
            row['per_subject_delta_pp'] = {
                f'S{subject:02d}': paired_counts(predictions['original'][(subject, seed)],
                                               predictions[method][(subject, seed)], labels_by_subject[subject])['delta_pp']
                for subject in SUBJECTS}
            result['same_seed'][method][str(seed)] = row
        best_seed = max(SEEDS, key=lambda seed: result['same_seed'][method][str(seed)]['accuracy'])
        result['best_common_seed'][method] = {
            'seed': best_seed, **{key: value for key, value in result['same_seed'][method][str(best_seed)].items()
                                 if key != 'paired_vs_original'}}
        best_seeds = {
            subject: max(SEEDS, key=lambda seed: float((predictions[method][(subject, seed)].argmax(1)
                                                       == labels_by_subject[subject]).mean()))
            for subject in SUBJECTS}
        probability = np.concatenate([predictions[method][(subject, best_seeds[subject])] for subject in SUBJECTS])
        result['best_of_three_per_subject'][method] = {
            'seeds': {f'S{subject:02d}': seed for subject, seed in best_seeds.items()},
            **scores(probability, labels, identities)}
        arm = {'csp_init': 'individual_csp', 'shuffled_init': 'shuffled_csp'}.get(method, 'original')
        selected_seeds = {subject: int(selections[f'S{subject:02d}_{arm}'].split('_s')[-1]) for subject in SUBJECTS}
        probability = np.concatenate([predictions[method][(subject, selected_seeds[subject])] for subject in SUBJECTS])
        selected_predictions[method] = probability
        result['validation_selected'][method] = {
            'seeds': {f'S{subject:02d}': seed for subject, seed in selected_seeds.items()},
            **scores(probability, labels, identities)}
        if method in ('full_covariance', 'band_spatial'):
            source = spatial_selection if method == 'full_covariance' else band_selection
            branch = 'full_covariance' if method == 'full_covariance' else 'individual_csp'
            weights = {f'S{subject:02d}': source['runs'][f'S{subject:02d}_{branch}_s{selected_seeds[subject]}']['weight']
                       for subject in SUBJECTS}
            result['validation_selected'][method]['side_weights'] = weights
            result['validation_selected'][method]['weight_semantics'] = {
                'original_only_subjects': [subject for subject, weight in weights.items() if weight == 0],
                'classical_only_subjects': [subject for subject, weight in weights.items() if weight == 1]}
    reference = selected_predictions['original']
    for method, probability in selected_predictions.items():
        result['validation_selected'][method]['paired_vs_original'] = (
            paired(reference, probability, labels) if method in PRIMARY else paired_counts(reference, probability, labels))
        result['validation_selected'][method]['per_subject_paired'] = {
            f'S{subject:02d}': paired_counts(reference[identities == subject], probability[identities == subject],
                                           labels[identities == subject]) for subject in SUBJECTS}
        if method in PRIMARY:
            result['validation_selected'][method]['group_paired'] = {
                name: paired_counts(reference[mask], probability[mask], labels[mask])
                for name, mask in [('low4', np.isin(identities, sorted(LOW))),
                                   ('high5', ~np.isin(identities, sorted(LOW)))]}
    write_json(OUT / 'all9_summary.json', result)
    aliases = {'original': 'original', 'individual_csp': 'csp_init', 'shuffled_csp': 'shuffled_init',
               'full_covariance_bypass': 'full_covariance', 'band_spatial_bypass': 'band_spatial'}
    selected_aliases = {'original': 'original', 'csp_init': 'csp_init',
                        'full_covariance_bypass': 'full_covariance', 'band_spatial_bypass': 'band_spatial'}
    compact = {
        'scope': result['scope'], 'detailed_summary': 'all9_summary.json',
        'best_of_three_per_subject': {
            f'S{subject:02d}': {alias: result['best_of_three_per_subject'][method]['per_subject'][f'S{subject:02d}']
                                for alias, method in aliases.items()} for subject in SUBJECTS},
        'validation_selected_seed': {
            f'S{subject:02d}': {alias: result['validation_selected'][method]['per_subject'][f'S{subject:02d}']
                                for alias, method in selected_aliases.items()} for subject in SUBJECTS},
    }
    write_json(OUT / 'summary.json', compact)
    for subject in SUBJECTS:
        print(f'S{subject:02d}', {method: round(result['best_of_three_per_subject'][method]['per_subject'][f'S{subject:02d}'] * 100, 2)
                                for method in PRIMARY}, flush=True)
    print('validation_selected', {method: {key: row[key] for key in ('accuracy', 'low4', 'high5', 'paired_vs_original')}
                                  for method, row in result['validation_selected'].items() if method in PRIMARY}, flush=True)


if __name__ == '__main__':
    main()
