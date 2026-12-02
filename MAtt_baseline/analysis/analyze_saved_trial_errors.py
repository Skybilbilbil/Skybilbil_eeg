"""复核已保存的九人预测、随机种子一致性与原始专家伪迹标记。

只读取既有预测和数据标记，所有分类结果均来自已完成的运行。
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'MAtt_baseline/results'
OUT = BASE / 'saved_trial_error_audit'
RAW = Path.home() / 'mne_data/MNE-bnci-data/~bci/database/001-2014'
SEEDS = (42, 2024, 7)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact_comparison(correct, flagged, subjects, labels):
    # 按人及真实类别分层，避免把被试和类别难度差异混入伪迹关联。
    numerator, denominator = 0., 0.
    strata = []
    for subject in range(1, 10):
        for label in range(4):
            mask = (subjects == subject) & (labels == label)
            a = int((mask & flagged & ~correct).sum())
            b = int((mask & flagged & correct).sum())
            c = int((mask & ~flagged & ~correct).sum())
            d = int((mask & ~flagged & correct).sum())
            assert a + b + c + d == 72
            numerator += a * d / 72
            denominator += b * c / 72
            strata.append({'subject': subject, 'class': label, 'flagged_error': a,
                           'flagged_correct': b, 'unflagged_error': c, 'unflagged_correct': d})
    return {'flagged_trials': int(flagged.sum()), 'unflagged_trials': int((~flagged).sum()),
            'flagged_errors': int((flagged & ~correct).sum()),
            'unflagged_errors': int((~flagged & ~correct).sum()),
            'flagged_error_rate': float((~correct[flagged]).mean()),
            'unflagged_error_rate': float((~correct[~flagged]).mean()),
            'error_fraction_with_artifact_flag': float(flagged[~correct].mean()),
            'stratified_Mantel_Haenszel_error_odds_ratio': numerator / denominator,
            'strata': strata}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs, labels_all, flags_all, subjects_all = [], [], [], []
    originals, transfers, materials = [], [], []
    per_subject = {}
    for subject in range(1, 10):
        key = f'S{subject:02d}'
        predictions = []
        for seed in SEEDS:
            path = BASE / f'individual_csp_init/{key}_original_s{seed}_test.npz'
            cached = np.load(path)
            inputs.append(path)
            if predictions:
                np.testing.assert_array_equal(labels, cached['labels'])
            labels = cached['labels']
            predictions.append(cached['probability'])
        path = BASE / f'standard_personal_transfer/{key}_predictions.npz'
        adapted = np.load(path)
        inputs.append(path)
        np.testing.assert_array_equal(labels, adapted['labels'])
        np.testing.assert_array_equal(predictions[0], adapted['original'])
        path = RAW / f'A{subject:02d}E.mat'
        runs = np.atleast_1d(loadmat(path, squeeze_me=True, struct_as_record=False)['data'])
        inputs.append(path)
        raw_labels, flags = [], []
        for run in runs:
            target = np.asarray(run.y).reshape(-1)
            if target.size:
                artifact = np.asarray(run.artifacts).reshape(-1)
                assert len(target) == len(artifact) == 48
                assert np.isin(artifact, (0, 1)).all()
                raw_labels.extend(target.astype(int) - 1)
                flags.extend(artifact.astype(bool))
        np.testing.assert_array_equal(raw_labels, labels)
        flags = np.asarray(flags, dtype=bool)
        probability = np.stack(predictions, axis=1)
        correct = probability.argmax(2) == labels[:, None]
        transfer_correct = adapted['tl'].argmax(1) == labels
        material_correct = adapted['material'].argmax(1) == labels
        per_subject[key] = {
            'seed42_errors': int((~correct[:, 0]).sum()),
            'seed42_errors_corrected_by_another_seed': int((~correct[:, 0] & correct[:, 1:].any(1)).sum()),
            'all3_seeds_wrong': int((~correct.any(1)).sum()),
            'seed42_errors_corrected_by_transfer': int((~correct[:, 0] & transfer_correct).sum()),
            'seed42_correct_spoiled_by_transfer': int((correct[:, 0] & ~transfer_correct).sum()),
            'artifact_flagged_trials': int(flags.sum()),
            'artifact_flagged_errors': int((flags & ~correct[:, 0]).sum()),
            'unflagged_errors': int((~flags & ~correct[:, 0]).sum()),
        }
        originals.append(probability)
        transfers.append(adapted['tl'])
        materials.append(adapted['material'])
        labels_all.append(labels)
        flags_all.append(flags)
        subjects_all.append(np.full(288, subject))
    labels, flags, subjects = map(np.concatenate, (labels_all, flags_all, subjects_all))
    probability = np.concatenate(originals)
    correct = probability.argmax(2) == labels[:, None]
    transfer_correct = np.concatenate(transfers).argmax(1) == labels
    material_correct = np.concatenate(materials).argmax(1) == labels
    baseline_error = ~correct[:, 0]
    hand = labels < 2
    path = BASE / 'report_mu_prior/mu_hand_predictions.npz'
    mu = np.load(path)
    inputs.append(path)
    np.testing.assert_array_equal(mu['labels'], labels[hand])
    np.testing.assert_array_equal(mu['subjects'], subjects[hand])
    neural_hand_correct = probability[hand, 0, :2].argmax(1) == labels[hand]
    mu_hand_correct = mu['matched'].argmax(1) == labels[hand]
    result = {
        'scope': 'Retrospective descriptive audit of saved predictions; zero new model training or parameter selection.',
        'data': 'All9 official E288; original MAtt author438 noEA; cached seed42/2024/7 and seed42 standard transfer.',
        'artifact_definition': 'Original BNCI A0XE run.artifacts expert trial annotations; labels and full288 chronological sequence matched.',
        'artifact_limit': 'Original raw whole-trial flag; processed438point input may attenuate artifacts or omit their time interval. Unflagged does not certify artifact-free.',
        'source_sha256': digest(Path(__file__)),
        'input_sha256': {str(path): digest(path) for path in inputs},
        'per_subject': per_subject,
        'consistency': {
            'trials': len(labels), 'seed42_errors': int(baseline_error.sum()),
            'correct_in_0_1_2_3_seeds': np.bincount(correct.sum(1), minlength=4).tolist(),
            'seed42_errors_corrected_by_another_seed': int((baseline_error & correct[:, 1:].any(1)).sum()),
            'seed42_errors_corrected_by_transfer': int((baseline_error & transfer_correct).sum()),
            'seed42_correct_spoiled_by_transfer': int((~baseline_error & ~transfer_correct).sum()),
            'seed42_errors_corrected_by_material': int((baseline_error & material_correct).sum()),
            'seed42_correct_spoiled_by_material': int((~baseline_error & ~material_correct).sum()),
        },
        'artifact_association_seed42': artifact_comparison(correct[:, 0], flags, subjects, labels),
        'artifact_association_transfer': artifact_comparison(transfer_correct, flags, subjects, labels),
        'mu_vs_MAtt_hand_conditional': {
            'trials': int(hand.sum()), 'mu_accuracy': float(mu_hand_correct.mean()),
            'MAtt_seed42_accuracy': float(neural_hand_correct.mean()),
            'mu_correct_MAtt_wrong': int((mu_hand_correct & ~neural_hand_correct).sum()),
            'mu_wrong_MAtt_correct': int((~mu_hand_correct & neural_hand_correct).sum()),
            'both_wrong': int((~mu_hand_correct & ~neural_hand_correct).sum()),
            'both_correct': int((mu_hand_correct & neural_hand_correct).sum()),
            'scope': 'True hand trials only; compare two hand logits, not four-class deployment accuracy.'},
    }
    with (OUT / 'trials.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['subject', 'E_trial_index', 'label', 'expert_artifact_flag',
                         'seed42_correct', 'seed2024_correct', 'seed7_correct', 'transfer_correct', 'material_correct'])
        for index in range(len(labels)):
            writer.writerow([subjects[index], index % 288, labels[index], int(flags[index]),
                             *correct[index].astype(int), int(transfer_correct[index]), int(material_correct[index])])
    (OUT / 'saved_trial_error_audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print('Saved prediction consistency', result['consistency'])
    for name in ('artifact_association_seed42', 'artifact_association_transfer', 'mu_vs_MAtt_hand_conditional'):
        print(name, {key: value for key, value in result[name].items() if key != 'strata'})


if __name__ == '__main__':
    main()
