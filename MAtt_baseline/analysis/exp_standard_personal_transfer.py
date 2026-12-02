"""原版MAtt的多被试预训练到完整个人微调，九人seed42配对比较。

源训练排除当前目标人，个人T标签用于完整微调，E保持目标日评价。
复用原版个人基线与训练折材料，全部T选择冻结后评价E。
"""
import argparse
import copy
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat

# 先导入原版训练工具，保证mAtt包来自已有强个人基线的同一源码。
from exp_material_tf_gate import (
    ROOT, DATA, BASELINES, SUBJECTS, MATERIAL, TimeFrequencyGate,
    make_model, load_training, probabilities, use_batched, StiefelParameter,
    MixOptimizer, write_json, material_initialization,
)
from exp_individual_ratio_spectrum import covariance, measure, spectral_score, revised_probability

OUT = ROOT / 'MAtt_baseline/results/standard_personal_transfer'
ARMS = ('tl', 'free', 'material', 'shuffled')
SEED = 42
SOURCE_EPOCHS = 350
SOURCE_PATIENCE = 50
TARGET_EPOCHS = 200
TARGET_PATIENCE = 40
GAINS = (0., .25, .5, 1., 2., 4., 8., 16.)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TransferModel(torch.nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.gate = torch.nn.Identity() if arm == 'tl' else TimeFrequencyGate().cuda()
        self.matt = make_model(SEED)

    def forward(self, values):
        count = len(values)
        if count == 1:
            values = values.repeat(2, 1, 1, 1)
        return self.matt(self.gate(values))[:count]


def nll(probability, labels):
    return float(-np.log(np.maximum(probability[np.arange(len(labels)), labels], 1e-15)).mean())


def check_inputs():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    for name, expected in protocol['source_sha256'].items():
        assert digest(Path(name)) == expected, name
    for name, expected in json.loads((OUT / 'input_sha256.json').read_text()).items():
        assert digest(Path(name)) == expected, name


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'prepared.json').exists(), '已有冻结材料，请继续训练阶段'
    assert torch.cuda.is_available()
    sources = [Path(__file__), *sorted((ROOT / 'reproduce/official_matt_src/mAtt').glob('*.py')),
               Path(__file__).with_name('exp_material_tf_gate.py'),
               Path(__file__).with_name('exp_individual_csp_init.py'),
               Path(__file__).with_name('exp_individual_ratio_spectrum.py'),
               Path(__file__).with_name('analyze_personal_tf_calibration.py')]
    protocol = {
        'date': '2026-11-17', 'seed': SEED, 'subjects': list(SUBJECTS), 'arms': list(ARMS),
        'backbone': 'same official original MAtt as existing strong personal baseline;9026parameters',
        'data': 'official128Hz author124:562 slice438points; no extraEA, no preprocessing search',
        'split': 'same per-person original class-tail T252train36val; E288',
        'source': {'subjects': 'other8 only; target excluded from source train and source validation',
                   'train_n': 2016, 'validation_n': 288, 'max_epochs': SOURCE_EPOCHS,
                   'patience_epochs': SOURCE_PATIENCE, 'validation_every': 5, 'lr': .0005, 'weight_decay': .1},
        'target': {'max_epochs': TARGET_EPOCHS, 'patience_epochs': TARGET_PATIENCE,
                   'validation_every': 1, 'lr': .0001, 'weight_decay': .01,
                   'selection': 'minimum ordinary TvalCE including pretrained gate-off fallback and initial gate'},
        'optimizer': 'existing original MixOptimizer with Adam; batch128 including remainder; all parameters trainable',
        'material': 'five training split-half class-frequency-electrode-time contrast maps; same original252 indices',
        'controls': 'tl has original model; free/material/shuffled use same gate capacity, zero/own/shuffled initial values',
        'spectrum_extension': 'raw training-only four-class covariance M likelihood; six pairs, own basis fixed; own/donor/pooled eigenvalues',
        'gain_grid': GAINS,
        'primary_tests': 'material_report versus original/tl/free_report/shuffled_report, exact9person signflip Holm4',
        'secondary_tests': 'raw material versus tl/free/shuffled; M calibration of tl separately registered',
        'reference': 'https://www.mdpi.com/2076-3425/16/2/230, source-pretrain then target fine-tune structure',
        'scope': 'fixedseed42 exploratory; E historically reused; architecture/split differ from literature EEGNet and ATCNet',
        'source_sha256': {str(p): digest(p) for p in sources},
    }
    write_json(OUT / 'protocol.json', protocol)
    inputs = []
    checks = {}
    for subject in SUBJECTS:
        values, labels, training, validation = load_training(subject)
        old = np.load(ROOT / f'MAtt_baseline/results/material_tf_gate/S{subject:02d}_material.npz')
        np.testing.assert_array_equal(training, old['training'])
        np.testing.assert_array_equal(validation, old['validation'])
        source = np.load(MATERIAL / f'S{subject:02d}_calibration.npz')
        reliable, initial = material_initialization(source['class_patterns_A'], source['class_patterns_B'])
        np.testing.assert_array_equal(initial, old['material'])
        np.testing.assert_array_equal(np.sort(initial.ravel()), np.sort(old['shuffled'].ravel()))
        covariances, means, spectrum, basis = measure(values, labels, training)
        score = spectral_score(covariances, basis, spectrum)
        score_scale = max(float(score[training].std()), 1e-12)
        np.savez(OUT / f'S{subject:02d}_material.npz', training=training, validation=validation,
                 labels=labels, initial=initial, shuffled=old['shuffled'], reliable=reliable,
                 means=means, spectrum=spectrum, basis=basis, score_scale=score_scale)
        model = TransferModel('tl').eval()
        original = torch.load(BASELINES / f'S{subject:02d}_original_s42.pt', weights_only=True)
        model.matt.load_state_dict(original)
        actual = probabilities(model, torch.tensor(values[validation, None], device='cuda'))
        reference = np.load(BASELINES / f'S{subject:02d}_original_s42_validation.npy')
        error = float(np.abs(actual - reference).max())
        np.testing.assert_allclose(actual, reference, atol=2e-6, rtol=2e-6)
        checks[f'S{subject:02d}'] = {'original_T_validation_replay_error': error,
                                    'training': len(training), 'validation': len(validation)}
        inputs.extend([DATA / f'BCIC_S{subject:02d}_T.mat', DATA / f'BCIC_S{subject:02d}_E.mat',
                       BASELINES / f'S{subject:02d}_original_s42.pt',
                       BASELINES / f'S{subject:02d}_original_s42_test.npz',
                       MATERIAL / f'S{subject:02d}_calibration.npz', OUT / f'S{subject:02d}_material.npz'])
    write_json(OUT / 'input_sha256.json', {str(p): digest(p) for p in inputs})
    write_json(OUT / 'prepared.json', checks)
    print('All9 material and original-model equivalence verified', flush=True)


def fit(tag, model, values, labels, train_index, val_index, epochs, patience, rate, decay,
        initial_gate=None):
    record_path = OUT / f'{tag}_training.json'
    if record_path.exists():
        record = json.loads(record_path.read_text())
        assert digest(OUT / f'{tag}.pt') == record['checkpoint_sha256']
        assert digest(OUT / f'{tag}_validation.npy') == record['validation_sha256']
        return record
    tensor = torch.tensor(values[:, None], dtype=torch.float32, device='cuda')
    targets = torch.tensor(labels, dtype=torch.long, device='cuda')
    assert all(parameter.requires_grad for parameter in model.parameters())
    model.eval()
    fallback_probability = probabilities(model, tensor[val_index])
    fallback_loss = nll(fallback_probability, labels[val_index])
    best_loss, best_epoch, best_state = fallback_loss, -1, copy.deepcopy(model.state_dict())
    if initial_gate is not None:
        with torch.no_grad():
            model.gate.logit.copy_(torch.tensor(initial_gate, device='cuda'))
    initial_probability = probabilities(model, tensor[val_index])
    initial_loss = nll(initial_probability, labels[val_index])
    curve = [[0, initial_loss, float((initial_probability.argmax(1) == labels[val_index]).mean())]]
    if initial_loss < best_loss - 1e-7:
        best_loss, best_epoch, best_state = initial_loss, 0, copy.deepcopy(model.state_dict())
    optimizer = MixOptimizer(torch.optim.Adam(model.parameters(), lr=rate, weight_decay=decay))
    rng = np.random.default_rng(SEED)
    started, last_improvement = time.time(), 0
    validation_every = 5 if tag.endswith('source') else 1
    timing = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()
        order = rng.permutation(train_index)
        for start in range(0, len(order), 128):
            index = order[start:start + 128]
            objective = F.cross_entropy(model(tensor[index]), targets[index])
            assert torch.isfinite(objective), (tag, epoch)
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
        timing.append(time.time() - epoch_start)
        if epoch % validation_every == 0 or epoch == epochs:
            probability = probabilities(model, tensor[val_index])
            validation_loss = nll(probability, labels[val_index])
            curve.append([epoch, validation_loss, float((probability.argmax(1) == labels[val_index]).mean())])
            if validation_loss < best_loss - 1e-7:
                best_loss, best_epoch, best_state = validation_loss, epoch, copy.deepcopy(model.state_dict())
                last_improvement = epoch
            if epoch - last_improvement >= patience:
                break
        if epoch == 5 or epoch % 50 == 0:
            progress = {'tag': tag, 'epoch': epoch, 'best_epoch': best_epoch,
                        'best_val_loss': best_loss, 'seconds': time.time() - started,
                        'recent_epoch_seconds': float(np.mean(timing[-5:]))}
            write_json(OUT / f'{tag}_progress.json', progress)
            print('progress', tag, progress, flush=True)
    model.load_state_dict(best_state)
    probability = probabilities(model, tensor[val_index])
    assert abs(nll(probability, labels[val_index]) - best_loss) < 2e-6
    torch.save(best_state, OUT / f'{tag}.pt')
    np.save(OUT / f'{tag}_validation.npy', probability)
    orthogonality = max(float((p.T @ p - torch.eye(p.shape[1], device='cuda')).norm())
                        for p in model.parameters() if isinstance(p, StiefelParameter))
    record = {'tag': tag, 'best_epoch': best_epoch, 'stopped_epoch': epoch, 'val_loss': best_loss,
              'fallback_val_loss': fallback_loss, 'curve': curve, 'seconds': time.time() - started,
              'orthogonality_error': orthogonality,
              'trainable_parameters': sum(p.numel() for p in model.parameters()),
              'checkpoint_sha256': digest(OUT / f'{tag}.pt'),
              'validation_sha256': digest(OUT / f'{tag}_validation.npy')}
    write_json(record_path, record)
    print('complete', tag, 'best_epoch', best_epoch, 'valCE', round(best_loss, 5),
          'seconds', round(record['seconds'], 1), flush=True)
    return record


def train_sources():
    check_inputs()
    data = {subject: load_training(subject) for subject in SUBJECTS}
    records = {}
    for target in SUBJECTS:
        others = [subject for subject in SUBJECTS if subject != target]
        values = np.concatenate([data[subject][0] for subject in others])
        labels = np.concatenate([data[subject][1] for subject in others])
        training = np.concatenate([data[subject][2] + offset * 288 for offset, subject in enumerate(others)])
        validation = np.concatenate([data[subject][3] + offset * 288 for offset, subject in enumerate(others)])
        assert len(training) == 2016 and len(validation) == 288
        model = TransferModel('tl')
        record = fit(f'S{target:02d}_source', model, values, labels, training, validation,
                     SOURCE_EPOCHS, SOURCE_PATIENCE, .0005, .1)
        records[f'S{target:02d}'] = {'source_subjects': others, **record}
    write_json(OUT / 'sources_complete.json', records)


def train_targets():
    check_inputs()
    assert (OUT / 'sources_complete.json').exists()
    records = {}
    for target in SUBJECTS:
        values, labels, training, validation = load_training(target)
        material = np.load(OUT / f'S{target:02d}_material.npz')
        source = torch.load(OUT / f'S{target:02d}_source.pt', weights_only=True)
        assert all(key.startswith('matt.') for key in source)
        backbone = {key.removeprefix('matt.'): value for key, value in source.items()}
        for arm in ARMS:
            model = TransferModel(arm)
            model.matt.load_state_dict(backbone)
            initial = None
            if arm != 'tl':
                initial = np.zeros_like(material['initial']) if arm == 'free' else material['initial' if arm == 'material' else 'shuffled']
            tag = f'S{target:02d}_{arm}'
            records[tag] = fit(tag, model, values, labels, training, validation,
                               TARGET_EPOCHS, TARGET_PATIENCE, .0001, .01, initial_gate=initial)
    assert len(records) == 36
    write_json(OUT / 'targets_complete.json', records)


def material_spectra(subject):
    all_material = {s: dict(np.load(OUT / f'S{s:02d}_material.npz')) for s in SUBJECTS}
    personal = all_material[subject]
    spectra = {'personal': personal['spectrum'],
               'pooled': np.exp(np.mean([np.log(all_material[s]['spectrum']) for s in SUBJECTS if s != subject], axis=0)),
               'donor': all_material[subject % 9 + 1]['spectrum']}
    return personal, spectra


def select():
    check_inputs()
    assert (OUT / 'targets_complete.json').exists()
    assert not (OUT / 'selection.json').exists(), 'T选择已冻结，请继续evaluate'
    selection = {}
    for subject in SUBJECTS:
        values, labels, _, validation = load_training(subject)
        personal, spectra = material_spectra(subject)
        covariances = covariance(values[validation])
        for arm in ARMS:
            probability = np.load(OUT / f'S{subject:02d}_{arm}_validation.npy')
            for spectrum_arm, spectrum in spectra.items():
                score = spectral_score(covariances, personal['basis'], spectrum) / personal['score_scale']
                curve = [{'gain': gain, 'val_loss': nll(revised_probability(probability, score, gain), labels[validation])}
                         for gain in GAINS]
                minimum = min(row['val_loss'] for row in curve)
                chosen = next(row for row in curve if row['val_loss'] <= minimum + 1e-7)
                key = f'S{subject:02d}_{arm}_{spectrum_arm}'
                selection[key] = {'selected': chosen, 'curve': curve}
    write_json(OUT / 'selection.json', selection)
    frozen = [OUT / 'selection.json', OUT / 'sources_complete.json', OUT / 'targets_complete.json',
              *sorted(OUT.glob('*.pt')), *sorted(OUT.glob('*_validation.npy'))]
    write_json(OUT / 'selection_sha256.json', {str(p): digest(p) for p in frozen})
    print('All9 source/target models and108 M-score selections frozen', flush=True)


def summarize(probability, labels):
    correct = (probability.argmax(1) == labels).reshape(9, 288)
    low = np.array([subject in (2, 4, 5, 6) for subject in SUBJECTS])
    return {'accuracy': float(correct.mean()), 'low4': float(correct[low].mean()),
            'high5': float(correct[~low].mean()),
            'per_subject': {f'S{s:02d}': float(row.mean()) for s, row in zip(SUBJECTS, correct)}}


def evaluate():
    check_inputs()
    for name, expected in json.loads((OUT / 'selection_sha256.json').read_text()).items():
        assert digest(Path(name)) == expected, name
    selection = json.loads((OUT / 'selection.json').read_text())
    labels_all, predictions = [], {}
    replay_error = 0.
    for subject in SUBJECTS:
        data = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat', variable_names=['x_test', 'y_test'])
        values = data['x_test'][:, :, 124:562].astype(np.float32)
        labels = data['y_test'].reshape(-1).astype(np.int64)
        baseline = np.load(BASELINES / f'S{subject:02d}_original_s42_test.npz')
        np.testing.assert_array_equal(baseline['labels'], labels)
        np.testing.assert_array_equal(np.bincount(labels), [72] * 4)
        labels_all.append(labels)
        current = {'original': baseline['probability']}
        personal, spectra = material_spectra(subject)
        covariances = covariance(values)
        training_values, _, _, validation = load_training(subject)
        for arm in ARMS:
            model = TransferModel(arm)
            model.load_state_dict(torch.load(OUT / f'S{subject:02d}_{arm}.pt', weights_only=True))
            actual = probabilities(model, torch.tensor(values[:, None], device='cuda'))
            current[arm] = actual
            replay = probabilities(model, torch.tensor(training_values[validation, None], device='cuda'))
            reference = np.load(OUT / f'S{subject:02d}_{arm}_validation.npy')
            replay_error = max(replay_error, float(np.abs(replay - reference).max()))
            np.testing.assert_allclose(replay, reference, atol=2e-6, rtol=2e-6)
            for spectrum_arm, spectrum in spectra.items():
                score = spectral_score(covariances, personal['basis'], spectrum) / personal['score_scale']
                gain = selection[f'S{subject:02d}_{arm}_{spectrum_arm}']['selected']['gain']
                current[f'{arm}_{spectrum_arm}'] = revised_probability(actual, score, gain)
        payload = {'labels': labels}
        for name, probability in current.items():
            assert np.isfinite(probability).all()
            np.testing.assert_allclose(probability.sum(1), 1, atol=2e-6)
            predictions.setdefault(name, []).append(probability)
            payload[name] = probability
        np.savez(OUT / f'S{subject:02d}_predictions.npz', **payload)
    labels = np.concatenate(labels_all)
    predictions = {name: np.concatenate(parts) for name, parts in predictions.items()}
    metrics = {name: summarize(probability, labels) for name, probability in predictions.items()}
    comparisons = [('material_personal', control) for control in ('original', 'tl', 'free_personal', 'shuffled_donor')]
    comparisons += [('tl', 'original'), ('material', 'tl'), ('material', 'free'), ('material', 'shuffled'),
                    ('tl_personal', 'tl'), ('material_personal', 'material_pooled'), ('material_personal', 'material_donor')]
    tests = {}
    signs = np.array(list(itertools.product((-1., 1.), repeat=9)))
    for left, right in comparisons:
        difference = np.array([metrics[left]['per_subject'][f'S{s:02d}'] - metrics[right]['per_subject'][f'S{s:02d}'] for s in SUBJECTS])
        p = float((np.abs((signs * difference).mean(1)) >= abs(difference.mean()) - 1e-12).mean())
        tests[f'{left}_vs_{right}'] = {'delta_pp': 100 * float(difference.mean()),
                                      'subject_delta_pp': (100 * difference).tolist(), 'signflip_p': p}
    for keys, field in ((list(tests)[:4], 'primary_Holm4_p'), (list(tests), 'all_Holm11_p')):
        adjusted = 0.
        for rank, key in enumerate(sorted(keys, key=lambda k: tests[k]['signflip_p'])):
            adjusted = max(adjusted, min(1., (len(keys) - rank) * tests[key]['signflip_p']))
            tests[key][field] = adjusted
    result = {'protocol': json.loads((OUT / 'protocol.json').read_text()), 'metrics': metrics, 'tests': tests}
    write_json(OUT / 'standard_personal_transfer.json', result)
    write_json(OUT / 'verification.json', {'all36_validation_replay_max_error': replay_error,
                                         'all9_labels_match_original': True, 'finite_normalized_predictions': True})
    check_inputs()
    print('E results', {name: round(row['accuracy'] * 100, 3) for name, row in metrics.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('prepare', 'source', 'target', 'select', 'evaluate'), required=True)
    parser.add_argument('--seed', type=int, choices=(42,), default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    use_batched(True)
    {'prepare': prepare, 'source': train_sources, 'target': train_targets,
     'select': select, 'evaluate': evaluate}[args.stage]()


if __name__ == '__main__':
    main()
