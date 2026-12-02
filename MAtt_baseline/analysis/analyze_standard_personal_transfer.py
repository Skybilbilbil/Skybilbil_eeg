"""复核标准个人迁移的来源、T选择、E预测和被试级检验，导出逐人表图。"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.io import loadmat

from exp_standard_personal_transfer import (
    OUT, DATA, SUBJECTS, ARMS, GAINS, TransferModel, check_inputs, digest,
    load_training, probabilities, material_spectra, covariance, spectral_score,
    revised_probability, nll, use_batched, write_json, summarize,
)


def verify():
    check_inputs()
    frozen = json.loads((OUT / 'selection_sha256.json').read_text())
    for name, expected in frozen.items():
        assert digest(Path(name)) == expected, name
    sources = json.loads((OUT / 'sources_complete.json').read_text())
    targets = json.loads((OUT / 'targets_complete.json').read_text())
    selection = json.loads((OUT / 'selection.json').read_text())
    result = json.loads((OUT / 'standard_personal_transfer.json').read_text())
    assert len(sources) == 9 and len(targets) == 36 and len(selection) == 108
    data = {subject: load_training(subject) for subject in SUBJECTS}
    validation_error, prediction_error, orthogonality_error = 0., 0., 0.
    correct_counts = {name: [] for name in result['metrics']}
    for subject in SUBJECTS:
        key = f'S{subject:02d}'
        source = sources[key]
        others = [other for other in SUBJECTS if other != subject]
        assert source['source_subjects'] == others
        train_labels = np.concatenate([data[other][1][data[other][2]] for other in others])
        np.testing.assert_array_equal(np.bincount(train_labels), [504] * 4)
        source_values = np.concatenate([data[other][0][data[other][3]] for other in others])
        source_labels = np.concatenate([data[other][1][data[other][3]] for other in others])
        np.testing.assert_array_equal(np.bincount(source_labels), [72] * 4)
        values, labels, training, validation = data[subject]
        assert len(training) == 252 and len(validation) == 36
        assert not np.intersect1d(training, validation).size
        material, spectra = material_spectra(subject)
        np.testing.assert_array_equal(material['training'], training)
        np.testing.assert_array_equal(material['validation'], validation)
        np.testing.assert_array_equal(np.sort(material['initial'].ravel()), np.sort(material['shuffled'].ravel()))
        test = loadmat(DATA / f'BCIC_{key}_E.mat', variable_names=['x_test', 'y_test'])
        test_values = test['x_test'][:, :, 124:562].astype(np.float32)
        test_labels = test['y_test'].reshape(-1).astype(int)
        saved = np.load(OUT / f'{key}_predictions.npz')
        np.testing.assert_array_equal(saved['labels'], test_labels)
        np.testing.assert_array_equal(np.bincount(test_labels), [72] * 4)
        val_covariance, test_covariance = covariance(values[validation]), covariance(test_values)
        for arm in ('source', *ARMS):
            tag = f'{key}_{arm}'
            record = json.loads((OUT / f'{tag}_training.json').read_text())
            registered = {name: value for name, value in source.items() if name != 'source_subjects'} if arm == 'source' else targets[tag]
            assert record == registered
            assert digest(OUT / f'{tag}.pt') == record['checkpoint_sha256']
            assert digest(OUT / f'{tag}_validation.npy') == record['validation_sha256']
            minimum = min(record['fallback_val_loss'], *(row[1] for row in record['curve']))
            assert abs(minimum - record['val_loss']) < 2e-6
            if record['best_epoch'] == -1:
                assert abs(record['val_loss'] - record['fallback_val_loss']) < 2e-6
            else:
                chosen = next(row for row in record['curve'] if row[0] == record['best_epoch'])
                assert abs(chosen[1] - record['val_loss']) < 2e-6
            assert record['trainable_parameters'] == (9026 if arm in ('source', 'tl') else 12656)
            orthogonality_error = max(orthogonality_error, record['orthogonality_error'])
            model = TransferModel('tl' if arm == 'source' else arm)
            model.load_state_dict(torch.load(OUT / f'{tag}.pt', weights_only=True))
            validation_values = source_values if arm == 'source' else values[validation]
            validation_labels = source_labels if arm == 'source' else labels[validation]
            actual = probabilities(model, torch.tensor(validation_values[:, None], device='cuda'))
            stored = np.load(OUT / f'{tag}_validation.npy')
            validation_error = max(validation_error, float(np.abs(actual - stored).max()))
            np.testing.assert_allclose(actual, stored, atol=2e-6, rtol=2e-6)
            assert abs(nll(actual, validation_labels) - record['val_loss']) < 2e-6
            if arm == 'source':
                continue
            probability = probabilities(model, torch.tensor(test_values[:, None], device='cuda'))
            prediction_error = max(prediction_error, float(np.abs(probability - saved[arm]).max()))
            np.testing.assert_allclose(probability, saved[arm], atol=2e-6, rtol=2e-6)
            for spectrum_arm, spectrum in spectra.items():
                val_score = spectral_score(val_covariance, material['basis'], spectrum) / material['score_scale']
                losses = [nll(revised_probability(stored, val_score, gain), labels[validation]) for gain in GAINS]
                selected = selection[f'{key}_{arm}_{spectrum_arm}']
                np.testing.assert_allclose(losses, [row['val_loss'] for row in selected['curve']], atol=1e-10)
                gain = next(gain for gain, loss in zip(GAINS, losses) if loss <= min(losses) + 1e-7)
                assert selected['selected']['gain'] == gain
                test_score = spectral_score(test_covariance, material['basis'], spectrum) / material['score_scale']
                revised = revised_probability(probability, test_score, gain)
                cached = saved[f'{arm}_{spectrum_arm}']
                prediction_error = max(prediction_error, float(np.abs(revised - cached).max()))
                np.testing.assert_allclose(revised, cached, atol=2e-6, rtol=2e-6)
        for name in correct_counts:
            probability = saved[name]
            assert probability.shape == (288, 4) and np.isfinite(probability).all()
            np.testing.assert_allclose(probability.sum(1), 1, atol=2e-6)
            count = int((probability.argmax(1) == test_labels).sum())
            correct_counts[name].append(count)
            assert abs(count / 288 - result['metrics'][name]['per_subject'][key]) < 1e-12
    low = np.array([subject in (2, 4, 5, 6) for subject in SUBJECTS])
    for name, counts in correct_counts.items():
        counts = np.array(counts)
        metrics = result['metrics'][name]
        for field, value in (('accuracy', counts.mean() / 288), ('low4', counts[low].mean() / 288),
                             ('high5', counts[~low].mean() / 288)):
            assert abs(value - metrics[field]) < 1e-12
    signs = np.array(list(itertools.product((-1, 1), repeat=9)))
    tests = result['tests']
    for name, test in tests.items():
        left, right = name.split('_vs_')
        difference = np.array(correct_counts[left]) - np.array(correct_counts[right])
        p = float((np.abs(signs @ difference) >= abs(difference.sum())).mean())
        assert p == test['signflip_p']
        assert abs(difference.mean() / 288 * 100 - test['delta_pp']) < 1e-10
    for names, field in ((list(tests)[:4], 'primary_Holm4_p'), (list(tests), 'all_Holm11_p')):
        ordered = sorted(names, key=lambda name: tests[name]['signflip_p'])
        adjusted = np.maximum.accumulate([min(1, (len(names) - rank) * tests[name]['signflip_p'])
                                          for rank, name in enumerate(ordered)])
        for name, value in zip(ordered, adjusted):
            assert value == tests[name][field]
    verification = json.loads((OUT / 'verification.json').read_text())
    verification.update({'all45_checkpoint_and_validation_hashes': True,
                         'all9_sources_exclude_target': True, 'all45_CE_selections_recounted': True,
                         'all108_gain_selections_recounted': True, 'all17_accuracy_recounts': True,
                         'all11_exact_signflip_and_Holm_recounts': True,
                         'all45_validation_replay_error': validation_error,
                         'all36_E_and108_M_prediction_replay_error': prediction_error,
                         'maximum_recorded_Stiefel_error': orthogonality_error,
                         'all_source_seconds': sum(row['seconds'] for row in sources.values()),
                         'all_target_seconds': sum(row['seconds'] for row in targets.values())})
    write_json(OUT / 'verification.json', verification)
    return result


def export(result):
    metrics = result['metrics']
    with (OUT / 'all9_results.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['subject', *metrics])
        for subject in SUBJECTS:
            key = f'S{subject:02d}'
            writer.writerow([key, *[100 * row['per_subject'][key] for row in metrics.values()]])
        for key in ('accuracy', 'low4', 'high5'):
            writer.writerow([key, *[100 * row[key] for row in metrics.values()]])
    methods = [('original', 'Target-only'), ('tl', 'Ordinary transfer'),
               ('material_personal', 'Transfer + report')]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={'width_ratios': [2, 1]})
    positions = np.arange(9)
    for offset, (name, label) in enumerate(methods):
        values = [100 * metrics[name]['per_subject'][f'S{subject:02d}'] for subject in SUBJECTS]
        axes[0].bar(positions + (offset - 1) * .25, values, width=.25, label=label)
    axes[0].set_xticks(positions, [f'S{subject:02d}' for subject in SUBJECTS])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel('E accuracy (%)')
    axes[0].legend(frameon=False, fontsize=9)
    controls = [('tl', 'Ordinary'), ('free', 'Free gate'), ('material', 'Own gate'),
                ('shuffled', 'Shuffled gate'), ('material_personal', 'Own gate + M'),
                ('shuffled_donor', 'Shuffled + donor M')]
    means = [100 * metrics[name]['accuracy'] for name, _ in controls]
    axes[1].barh(np.arange(len(controls)), means)
    axes[1].set_yticks(np.arange(len(controls)), [label for _, label in controls])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel('Nine-person mean accuracy (%)')
    for index, value in enumerate(means):
        axes[1].text(value + 1, index, f'{value:.2f}', va='center', fontsize=9)
    fig.suptitle('Original MAtt | official T -> E | all nine people | seed 42')
    fig.tight_layout()
    fig.savefig(OUT / 'all9_transfer_results.png', dpi=180)
    plt.close(fig)


def diagnose():
    selection = json.loads((OUT / 'selection.json').read_text())
    diagnostics = {}
    for arm in ARMS:
        validation_before, validation_after, test_before, test_after = [], [], [], []
        validation_accuracy_before, validation_accuracy_after = [], []
        gains, corrected, spoiled = [], 0, 0
        for subject in SUBJECTS:
            key = f'S{subject:02d}'
            selected = selection[f'{key}_{arm}_personal']
            gains.append(selected['selected']['gain'])
            validation_before.append(selected['curve'][0]['val_loss'])
            validation_after.append(selected['selected']['val_loss'])
            values, labels, _, validation = load_training(subject)
            material, spectra = material_spectra(subject)
            score = spectral_score(covariance(values[validation]), material['basis'], spectra['personal']) / material['score_scale']
            val_probability = np.load(OUT / f'{key}_{arm}_validation.npy')
            revised = revised_probability(val_probability, score, gains[-1])
            validation_accuracy_before.append(float((val_probability.argmax(1) == labels[validation]).mean()))
            validation_accuracy_after.append(float((revised.argmax(1) == labels[validation]).mean()))
            prediction = np.load(OUT / f'{key}_predictions.npz')
            labels = prediction['labels']
            before, after = prediction[arm], prediction[f'{arm}_personal']
            test_before.append(nll(before, labels))
            test_after.append(nll(after, labels))
            first, second = before.argmax(1) == labels, after.argmax(1) == labels
            corrected += int((~first & second).sum())
            spoiled += int((first & ~second).sum())
        diagnostics[arm] = {
            'personal_M_gains_S01_to_S09': gains,
            'Tval_mean_CE_before': float(np.mean(validation_before)),
            'Tval_mean_CE_after': float(np.mean(validation_after)),
            'Tval_accuracy_before': float(np.mean(validation_accuracy_before)),
            'Tval_accuracy_after': float(np.mean(validation_accuracy_after)),
            'E_mean_CE_before': float(np.mean(test_before)),
            'E_mean_CE_after': float(np.mean(test_after)),
            'E_corrected_trials': corrected, 'E_spoiled_trials': spoiled,
        }
    diagnostics['scope'] = 'Post-evaluation diagnostic only; frozen models and T selections unchanged.'
    write_json(OUT / 'material_effect_diagnostics.json', diagnostics)
    return diagnostics


def accuracy_selection():
    """保持原CE主结果，以T验证准确率选同一网格作补充，选点冻结后再计算E。"""
    check_inputs()
    supplement = OUT / 'accuracy_selection'
    supplement.mkdir(exist_ok=True)
    assert not (supplement / 'selection.json').exists()
    selection = {}
    for subject in SUBJECTS:
        values, labels, _, validation = load_training(subject)
        material, spectra = material_spectra(subject)
        covariances = covariance(values[validation])
        for arm in ARMS:
            probability = np.load(OUT / f'S{subject:02d}_{arm}_validation.npy')
            for spectrum_arm, spectrum in spectra.items():
                score = spectral_score(covariances, material['basis'], spectrum) / material['score_scale']
                curve = []
                for gain in GAINS:
                    revised = revised_probability(probability, score, gain)
                    curve.append({'gain': gain, 'accuracy': float((revised.argmax(1) == labels[validation]).mean()),
                                  'CE': nll(revised, labels[validation])})
                best_accuracy = max(row['accuracy'] for row in curve)
                candidates = [row for row in curve if row['accuracy'] >= best_accuracy - 1e-12]
                best_loss = min(row['CE'] for row in candidates)
                chosen = next(row for row in candidates if row['CE'] <= best_loss + 1e-7)
                selection[f'S{subject:02d}_{arm}_{spectrum_arm}'] = {'selected': chosen, 'curve': curve}
    write_json(supplement / 'selection.json', selection)
    protocol = {'scope': 'Exploratory supplement after primary E viewed; zero new training; original CE result retained',
                'criterion': 'maximum T36 accuracy; ties by minimum CE then smallest gain; unchanged eight gains',
                'frozen': {str(path): digest(path) for path in (Path(__file__), supplement / 'selection.json',
                                                               OUT / 'selection_sha256.json')}}
    write_json(supplement / 'protocol.json', protocol)
    print('Accuracy supplement108 T selections frozen before E recomputation', flush=True)
    labels_all, predictions = [], {}
    for subject in SUBJECTS:
        key = f'S{subject:02d}'
        saved = np.load(OUT / f'{key}_predictions.npz')
        labels = saved['labels']
        labels_all.append(labels)
        current = {name: saved[name] for name in ('original', *ARMS)}
        test = loadmat(DATA / f'BCIC_{key}_E.mat', variable_names=['x_test', 'y_test'])
        np.testing.assert_array_equal(labels, test['y_test'].reshape(-1))
        covariances = covariance(test['x_test'][:, :, 124:562].astype(np.float32))
        material, spectra = material_spectra(subject)
        for arm in ARMS:
            for spectrum_arm, spectrum in spectra.items():
                score = spectral_score(covariances, material['basis'], spectrum) / material['score_scale']
                gain = selection[f'{key}_{arm}_{spectrum_arm}']['selected']['gain']
                current[f'{arm}_{spectrum_arm}'] = revised_probability(current[arm], score, gain)
        np.savez(supplement / f'{key}_predictions.npz', labels=labels, **current)
        for name, probability in current.items():
            assert np.isfinite(probability).all()
            np.testing.assert_allclose(probability.sum(1), 1, atol=2e-6)
            predictions.setdefault(name, []).append(probability)
    labels = np.concatenate(labels_all)
    metrics = {name: summarize(np.concatenate(values), labels) for name, values in predictions.items()}
    original_tests = json.loads((OUT / 'standard_personal_transfer.json').read_text())['tests']
    signs = np.array(list(itertools.product((-1, 1), repeat=9)))
    tests = {}
    for name in original_tests:
        left, right = name.split('_vs_')
        difference = np.array([round(288 * (metrics[left]['per_subject'][f'S{s:02d}'] -
                                           metrics[right]['per_subject'][f'S{s:02d}'])) for s in SUBJECTS])
        p = float((np.abs(signs @ difference) >= abs(difference.sum())).mean())
        tests[name] = {'delta_pp': float(difference.mean() / 288 * 100), 'signflip_p': p}
    for names, field in ((list(tests)[:4], 'primary_Holm4_p'), (list(tests), 'all_Holm11_p')):
        adjusted = 0.
        for rank, name in enumerate(sorted(names, key=lambda name: tests[name]['signflip_p'])):
            adjusted = max(adjusted, min(1, (len(names) - rank) * tests[name]['signflip_p']))
            tests[name][field] = adjusted
    for name, expected in protocol['frozen'].items():
        assert digest(Path(name)) == expected
    write_json(supplement / 'results.json', {'protocol': protocol, 'metrics': metrics, 'tests': tests})
    print('Accuracy supplement E results', {name: round(row['accuracy'] * 100, 3) for name, row in metrics.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--accuracy-selection', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    use_batched(True)
    if args.accuracy_selection:
        accuracy_selection()
        raise SystemExit(0)
    result = verify()
    export(result)
    diagnose()
    print('45 checkpoint replays, 108 gain selections, 17 accuracy rows and 11 tests verified.')
