"""T材料分半可靠性初始化的频率×电极×时间门控，九人seed42。

报告中的类别、空间、时间对比在当前T输入重估，先验来自已保存分半图。
四组为原版、自由门控、本人材料初值、同一初值数值的位置置换。
固定27支100轮继续训练，全套T选择保存后再评价E。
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

from exp_individual_csp_init import (
    ROOT, DATA, OUT as BASELINES, SUBJECTS, MixOptimizer, StiefelParameter,
    load_training, make_model, probabilities, paired, use_batched, write_json,
)
from analyze_personal_tf_calibration import OFFICIAL_STARTS, CENTERS

OUT = ROOT / 'MAtt_baseline/results/material_tf_gate'
MATERIAL = ROOT / 'MAtt_baseline/results/personal_tf_calibration'
ARMS = ('free', 'material', 'shuffled')
EPOCHS = 100
SEED = 42


def material_initialization(first, second):
    # 每半的类对比已按类内SD标准化，沿类别求交叉乘积，再平均五次分半。
    reliability = np.maximum((first * second).sum(1).mean(0), 0)
    assert reliability.shape == (33, 22, 5) and reliability.mean() > 0
    initial = np.log1p(reliability / reliability.mean())
    initial -= initial.mean()
    return reliability, initial.transpose(1, 2, 0).astype(np.float32)


class TimeFrequencyGate(torch.nn.Module):
    """五个Hann帧的正、有界频率增益，经残差重叠相加返回438点。"""

    def __init__(self):
        super().__init__()
        self.logit = torch.nn.Parameter(torch.zeros(22, 5, 33))
        frequency = np.fft.rfftfreq(512, 1 / 128)
        anchors = np.r_[4., CENTERS, 40.]
        identity = np.pad(np.eye(33), ((1, 1), (0, 0)))
        basis = np.stack([np.interp(frequency, anchors, identity[:, b], left=0, right=0)
                          for b in range(33)], axis=1)
        index = OFFICIAL_STARTS[:, None] + np.arange(128)[None, :]
        window = torch.hann_window(128)
        coverage = torch.zeros(438).scatter_add(0, torch.tensor(index.reshape(-1)),
                                                 window.square().repeat(5))
        self.register_buffer('basis', torch.tensor(basis, dtype=torch.float32))
        self.register_buffer('index', torch.tensor(index.reshape(-1), dtype=torch.long))
        self.register_buffer('window', window)
        self.register_buffer('denominator', coverage.clamp_min(1))

    def offset(self):
        bounded = self.logit.tanh()
        # 中心化使三臂共用平均增益刻度，.1使连续频率增益落在[.8,1.2]。
        coefficients = .1 * (bounded - bounded.mean())
        return torch.einsum('ekb,fb->ekf', coefficients, self.basis)

    def forward(self, values):
        signal = values[:, 0]
        frames = torch.stack([signal[..., start:start + 128] for start in OFFICIAL_STARTS], dim=2)
        spectrum = torch.fft.rfft(frames * self.window, n=512, dim=-1)
        residual = torch.fft.irfft(spectrum * self.offset(), n=512, dim=-1)[..., :128]
        residual = residual * self.window
        index = self.index[None, None].expand(len(signal), 22, -1)
        restored = torch.zeros_like(signal).scatter_add(2, index, residual.flatten(2))
        # logit=0时残差严格为0，原信号前向及其输入梯度均为恒等。
        return (signal + restored / self.denominator)[:, None]


class GatedMAtt(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = TimeFrequencyGate().cuda()
        self.matt = make_model(SEED)

    def forward(self, values):
        # 上游模型squeeze会丢掉单试次batch维，复制后取回第一条。
        count = len(values)
        if count == 1:
            values = values.repeat(2, 1, 1, 1)
        return self.matt(self.gate(values))[:count]


def prepare():
    use_batched(True)
    records, source_hashes = {}, {}
    gate = TimeFrequencyGate().cuda()
    example = torch.randn(3, 1, 22, 438, device='cuda', requires_grad=True)
    actual = gate(example)
    torch.testing.assert_close(actual, example, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), example)[0], torch.ones_like(example), atol=0, rtol=0)
    with torch.no_grad():
        gate.logit.normal_(0, 4)
        offset = gate.offset()
        assert float(offset.min()) >= -.200001 and float(offset.max()) <= .200001
        frequency = torch.fft.rfftfreq(512, 1 / 128).cuda()
        assert torch.count_nonzero(offset[..., (frequency < 4) | (frequency > 40)]) == 0
    maximum_baseline_error = 0.
    for subject in SUBJECTS:
        x, y, training, validation = load_training(subject)
        path = MATERIAL / f'S{subject:02d}_calibration.npz'
        source = np.load(path)
        np.testing.assert_array_equal(source['training'], training)
        np.testing.assert_array_equal(source['validation'], validation)
        np.testing.assert_array_equal(source['labels'], y)
        score, initial = material_initialization(source['class_patterns_A'], source['class_patterns_B'])
        shuffled = np.random.default_rng(10000 + subject).permutation(initial.ravel()).reshape(initial.shape)
        np.testing.assert_array_equal(np.sort(initial.ravel()), np.sort(shuffled.ravel()))
        np.savez(OUT / f'S{subject:02d}_material.npz', reliability=score, material=initial,
                 shuffled=shuffled, training=training, validation=validation)
        model = GatedMAtt()
        weight = BASELINES / f'S{subject:02d}_original_s42.pt'
        model.matt.load_state_dict(torch.load(weight, weights_only=True))
        tensor = torch.tensor(x[validation, None], device='cuda')
        reference = np.load(BASELINES / f'S{subject:02d}_original_s42_validation.npy')
        probability = probabilities(model, tensor)
        error = float(np.abs(probability - reference).max())
        maximum_baseline_error = max(maximum_baseline_error, error)
        np.testing.assert_allclose(probability, reference, atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(probabilities(model, tensor[:1]), probability[:1], atol=2e-5, rtol=2e-5)
        model.train()
        model.gate.logit.grad = None
        F.cross_entropy(model(tensor), torch.tensor(y[validation], device='cuda')).backward()
        gradient = model.gate.logit.grad
        assert torch.isfinite(gradient).all() and float(gradient.norm()) > 0
        records[f'S{subject:02d}'] = {'initial_std': float(initial.std()),
                                     'positive_reliability_fraction': float((score > 0).mean()),
                                     'gate_gradient_norm': float(gradient.norm())}
        for file in (path, weight, BASELINES / f'S{subject:02d}_original_s42_validation.npy',
                     BASELINES / f'S{subject:02d}_original_s42_test.npz'):
            source_hashes[str(file.relative_to(ROOT))] = hashlib.sha256(file.read_bytes()).hexdigest()
    protocol = {
        'subjects': SUBJECTS, 'seed': SEED, 'arms': ARMS,
        'material_source': 'current T-reestimated standardized class frequency-electrode-time contrasts, five stratified split halves',
        'attribution_scope': 'joint structure in current expanded material, not isolated proof of historical ERD-performance correlation',
        'data': 'official128Hz author438, no extraEA, Ttrain252/validation36/E288',
        'prior': 'positive mean of cross-half class-contrast dot products; log1p(score/mean_score) centered; no validation or E labels',
        'gate': '22electrodes*5Hann128frames*33frequencyanchors6..38Hz;512FFT;linear interpolation with neutral4/40Hz edges; residual overlap-add',
        'gain': '1+.1*(tanh(logit)-mean(tanh(logit))) interpolated, continuous spectrum gain[.8,1.2]',
        'controls': 'free zero initial logits; own material initial logits; same values shuffled across joint coordinates',
        'initialization': 'all arms same existing original seed42 T-best neural weights, optimizer reset equally',
        'budget': '100 continuation epochs, Adam lr.0001 wd.1 wrapped originalMixOptimizer,bs128+124',
        'selection': 'minimum ordinary TvalCE among original gate-off fallback(epoch-1), initialized epoch0 and epochs1..100',
        'inference': 'same learned joint gate and original MAtt forward for all trials, no labels or rest needed',
        'fixed_design_choices': '100 epochs, learning rate and gain bound fixed for this pilot, no sweep',
        'primary_tests': 'material vs original/free/shuffled, paired nine-subject exact signflip Holm3',
        'scope': 'exploratory E historically reused; all this pilot T choices frozen before E evaluation; single seed',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'dependencies': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [Path(__file__).with_name('exp_individual_csp_init.py'),
                                   Path(__file__).with_name('analyze_personal_tf_calibration.py'),
                                   *sorted((ROOT / 'reproduce/official_matt_src/mAtt').glob('*.py'))]},
    }
    write_json(OUT / 'protocol.json', protocol)
    write_json(OUT / 'input_sha256.json', source_hashes)
    write_json(OUT / 'self_checks.json', {'zero_gate_input_and_gradient_exact_identity': True,
               'baseline_validation_max_error': maximum_baseline_error,
               'gain_bounds_and_neutral_outside_support': True, 'single_trial_forward_passed': True,
               'material_shuffle_same_value_multiset': True, 'subjects': records})
    print('All9 material preparation and gate self-checks passed', flush=True)


def train():
    spec = json.loads((OUT / 'protocol.json').read_text())
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == spec['source_sha256']
    selection = {}
    for subject in SUBJECTS:
        x, y, training, validation = load_training(subject)
        tensor, labels = torch.tensor(x[:, None], device='cuda'), torch.tensor(y, device='cuda')
        source = np.load(OUT / f'S{subject:02d}_material.npz')
        for arm in ARMS:
            tag = f'S{subject:02d}_{arm}_s42'
            record_path = OUT / f'{tag}_training.json'
            if record_path.exists():
                selection[tag] = json.loads(record_path.read_text())
                continue
            started = time.time()
            model = GatedMAtt()
            model.matt.load_state_dict(torch.load(BASELINES / f'S{subject:02d}_original_s42.pt', weights_only=True))
            model.eval()
            with torch.no_grad():
                fallback = float(F.cross_entropy(model(tensor[validation]), labels[validation]))
            best_loss, best_epoch, best_state = fallback, -1, copy.deepcopy(model.state_dict())
            initial = np.zeros((22, 5, 33), dtype=np.float32) if arm == 'free' else source[arm]
            with torch.no_grad():
                model.gate.logit.copy_(torch.tensor(initial, device='cuda'))
                logits = model(tensor[validation])
                loss = float(F.cross_entropy(logits, labels[validation]))
                accuracy = float((logits.argmax(1) == labels[validation]).float().mean())
            if loss < best_loss:
                best_loss, best_epoch, best_state = loss, 0, copy.deepcopy(model.state_dict())
            curve = [[0, loss, accuracy]]
            optimizer = MixOptimizer(torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=.1))
            rng = np.random.default_rng(SEED)
            for epoch in range(1, EPOCHS + 1):
                model.train()
                order = rng.permutation(training)
                for start in range(0, len(order), 128):
                    index = order[start:start + 128]
                    loss = F.cross_entropy(model(tensor[index]), labels[index])
                    assert torch.isfinite(loss), (tag, epoch)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    logits = model(tensor[validation])
                    loss = float(F.cross_entropy(logits, labels[validation]))
                    accuracy = float((logits.argmax(1) == labels[validation]).float().mean())
                curve.append([epoch, loss, accuracy])
                if loss < best_loss:
                    best_loss, best_epoch, best_state = loss, epoch, copy.deepcopy(model.state_dict())
            model.load_state_dict(best_state)
            torch.save(best_state, OUT / f'{tag}.pt')
            np.save(OUT / f'{tag}_validation.npy', probabilities(model, tensor[validation]))
            orthogonality = max(float((p.T @ p - torch.eye(p.shape[1], device='cuda')).norm())
                                for p in model.parameters() if isinstance(p, StiefelParameter))
            record = {'subject': subject, 'arm': arm, 'seed': SEED, 'fallback_val_loss': fallback,
                      'val_loss': best_loss, 'best_epoch': best_epoch, 'curve': curve,
                      'orthogonality_error': orthogonality, 'seconds': time.time() - started}
            write_json(record_path, record)
            selection[tag] = record
            print(tag, 'best_epoch', best_epoch, 'val_CE', best_loss, 'seconds', record['seconds'], flush=True)
    write_json(OUT / 'selection.json', {k: {'best_epoch': v['best_epoch'], 'val_loss': v['val_loss']}
                                      for k, v in selection.items()})
    write_json(OUT / 'training_complete.json', {'fits': len(selection),
               'seconds': sum(v['seconds'] for v in selection.values()),
               'max_stiefel_error': max(v['orthogonality_error'] for v in selection.values())})


def summarize(probability, labels):
    correct = (probability.argmax(1) == labels).reshape(9, -1)
    low = np.array([s in (2, 4, 5, 6) for s in SUBJECTS])
    return {'accuracy': float(correct.mean()), 'low4': float(correct[low].mean()),
            'high5': float(correct[~low].mean()),
            'per_subject': {f'S{s:02d}': float(row.mean()) for s, row in zip(SUBJECTS, correct)}}


def evaluate():
    spec = json.loads((OUT / 'protocol.json').read_text())
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == spec['source_sha256']
    assert json.loads((OUT / 'training_complete.json').read_text())['fits'] == 27
    all_labels, predictions = [], {arm: [] for arm in ('original', *ARMS)}
    for subject in SUBJECTS:
        source = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat')
        values = torch.tensor(source['x_test'][:, None, :, 124:562].astype(np.float32), device='cuda')
        labels = source['y_test'].reshape(-1).astype(np.int64)
        all_labels.append(labels)
        original = np.load(BASELINES / f'S{subject:02d}_original_s42_test.npz')['probability']
        output = {'labels': labels, 'original': original}
        for arm in ARMS:
            model = GatedMAtt()
            model.load_state_dict(torch.load(OUT / f'S{subject:02d}_{arm}_s42.pt', weights_only=True))
            output[arm] = probabilities(model, values)
        for arm in predictions:
            assert np.isfinite(output[arm]).all()
            np.testing.assert_allclose(output[arm].sum(1), 1, atol=1e-6)
            predictions[arm].append(output[arm])
        np.savez(OUT / f'S{subject:02d}_predictions.npz', **output)
    labels = np.concatenate(all_labels)
    predictions = {arm: np.concatenate(p) for arm, p in predictions.items()}
    result = {'scope': spec['scope'], 'seed': SEED,
              'metrics': {arm: summarize(p, labels) for arm, p in predictions.items()}, 'tests': {}}
    signs = np.array(list(itertools.product((-1, 1), repeat=9)))
    for control in ('original', 'free', 'shuffled'):
        difference = np.array([result['metrics']['material']['per_subject'][f'S{s:02d}']
                               - result['metrics'][control]['per_subject'][f'S{s:02d}'] for s in SUBJECTS])
        null = (signs * difference).mean(1)
        result['tests'][control] = {**paired(predictions[control], predictions['material'], labels),
            'subject_signflip_p': float((np.abs(null) >= abs(difference.mean()) - 1e-12).mean())}
    adjusted = 0.
    for rank, control in enumerate(sorted(result['tests'], key=lambda k: result['tests'][k]['subject_signflip_p'])):
        adjusted = max(adjusted, (3 - rank) * result['tests'][control]['subject_signflip_p'])
        result['tests'][control]['holm3_p'] = min(1., adjusted)
    write_json(OUT / 'material_tf_gate.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'train', 'evaluate'), required=True)
    parser.add_argument('--seed', choices=(42,), required=True, type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    use_batched(True)
    OUT.mkdir(parents=True, exist_ok=True)
    {'prepare': prepare, 'train': train, 'evaluate': evaluate}[args.stage]()
