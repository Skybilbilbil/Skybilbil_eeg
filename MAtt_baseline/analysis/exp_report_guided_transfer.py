"""九人共享MAtt到个人模型的材料引导迁移，三个小规模配对试验。

prepare只估计T画像，train保存全部个人权重，select冻结T选择，
evaluate最后读取E标签。各阶段可从已完成的同源码产物继续。
"""
import argparse
import copy
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat
from scipy.linalg import eigh
from scipy.special import softmax

# 当前共享包须在会改变sys.path的历史逐人模块之前加载。
from exp_shared_material_adapter import (
    ROOT, DATA, SUBJECTS, GAINS, OUT as POWER, shared_model, load_T,
    base_prediction, digest, write_json, loss, summary,
)
from exp_shared_spectrum_adapter import OUT as SPECTRUM
from exp_individual_ratio_spectrum import covariance, measure, spectral_score, revised_probability, PAIRS
from exp_material_tf_gate import TimeFrequencyGate, material_initialization
from analyze_personal_tf_calibration import (
    CENTERS, OFFICIAL_STARTS, NATIVE_STARTS, native_T, window_psd, band_power, class_maps,
)
from analyze_split_half_floor import per_trial, metrics_from, METRICS, CH
from exp_report_mu_prior import RAW

OUT = ROOT / 'MAtt_baseline/results/report_guided_transfer'
PARAMETER_ARMS = ('free', 'material', 'shuffled')
SOURCE_ARMS = ('uniform', 'matched', 'shuffled', 'spectrum_only', 'space_only', 'rest_only')
STATE_ARMS = ('ordinary', 'material', 'shuffled', 'pooled')
MIXES = (0., .1, .25, .5)
STRENGTHS = (0., .25, .5, 1.)
EPOCHS = 60
LEARNING_RATE = 1e-3
PRIOR_WEIGHT = .01
SEED = 42
JOINT_WEIGHTS = sorted([(a / 4, b / 4, (4 - a - b) / 4)
                        for a in range(5) for b in range(5 - a)],
                       key=lambda w: (sum(value > 0 for value in w), -w[0], -w[1]))


def split_halves(training, labels, seed):
    rng = np.random.default_rng(seed)
    first, second = [], []
    for label in range(4):
        group = rng.permutation(training[labels[training] == label])
        a, b = np.array_split(group, 2)
        first.extend(a)
        second.extend(b)
    return np.array(first), np.array(second)


def rest_profile(raw_rest, training, peak):
    frequency, psd, covariances = per_trial(raw_rest)
    metrics = metrics_from(frequency, psd, covariances, training)
    # 复用已核验的边界峰估计，防止旧地板工具在8/13Hz边界作无约束外插。
    assert 8 <= peak <= 13
    channel_psd = psd[training].mean(0).astype(np.float64)
    band = (frequency >= peak - 1.5) & (frequency <= peak + 1.5)
    channel_power = channel_psd[band].mean(0)
    metrics.update(iaf_hz=float(peak),
        alpha_pow_db=float(10 * np.log10(np.trapezoid(channel_psd[band].mean(1), frequency[band]) + 1e-30)),
        mu_focus_rel=float(channel_power.max() / channel_power.mean()),
        c3c4_asym_db=float(10 * np.log10(channel_power[CH['C4']] / channel_power[CH['C3']])))
    return metrics


def matrix_function(values, operation):
    eigenvalues, vectors = np.linalg.eigh(values)
    assert eigenvalues.min() > 0 or operation == 'exp'
    if operation == 'log':
        transformed = np.log(np.maximum(eigenvalues, 1e-6))
    elif operation == 'exp':
        transformed = np.exp(eigenvalues)
    else:
        transformed = eigenvalues ** float(operation)
    return (vectors * transformed[..., None, :]) @ np.swapaxes(vectors, -1, -2)


def before_normalization(model, values):
    values = values[:, None]
    values = model.channel_weight(values)
    values = model.In1(model.conv1(values))
    values = model.In2(model.conv2(values))
    return model.ract1(values)


def from_covariance(model, values):
    values = model.manifold_change(model.spdnorm(values))
    values, shape = model.att2(values)
    values = model.tangent(model.ract2(values))
    return model.linear(model.flat(values.view(shape[0], shape[1], -1)))


def latent_values(model, values, ea):
    tensor = torch.tensor(np.einsum('ij,njt->nit', ea, values).astype(np.float32), device='cuda')
    with torch.no_grad():
        covariances = torch.cat([before_normalization(model, tensor[s:s + 128])
                                 for s in range(0, len(tensor), 128)])
        probability = from_covariance(model, covariances).softmax(1).cpu().numpy()
    return covariances.cpu().numpy(), probability


def covariance_prediction(model, values):
    with torch.no_grad():
        tensor = torch.tensor(values, dtype=torch.float32, device='cuda')
        return torch.cat([from_covariance(model, tensor[s:s + 128]).softmax(1).cpu()
                          for s in range(0, len(tensor), 128)]).numpy()


def training_items():
    for subject in SUBJECTS:
        path = OUT / f'S{subject:02d}_material.npz'
        yield subject, dict(np.load(path))


def check_frozen():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    for name, expected in protocol['source_sha256'].items():
        assert digest(ROOT / name) == expected, name
    for name, expected in json.loads((OUT / 'input_sha256.json').read_text()).items():
        assert digest(Path(name)) == expected, name


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'prepared.json').exists(), '已有准备结果，继续后续阶段'
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    sources = [Path(__file__), Path(__file__).with_name('exp_material_tf_gate.py'),
               Path(__file__).with_name('exp_shared_material_adapter.py'),
               Path(__file__).with_name('exp_individual_ratio_spectrum.py'),
               Path(__file__).with_name('analyze_personal_tf_calibration.py'),
               Path(__file__).with_name('analyze_split_half_floor.py'),
               ROOT / 'MAtt_baseline/mAtt/mAtt.py', ROOT / 'MAtt_baseline/mAtt/spd.py']
    parent = json.loads((POWER / 'protocol.json').read_text())
    protocol = {
        'date': '2026-11-17', 'seed': SEED, 'subjects': SUBJECTS,
        'base': parent['checkpoint'], 'data': 'official128Hz full562 and existing per-person transductive EA',
        'split': 'same optimizer_projection2203train389val; each persons T training244-246 and val42-44',
        'parameter_transfer': {'arms': PARAMETER_ARMS, 'epochs': EPOCHS, 'lr': LEARNING_RATE,
            'batch_size': 128, 'optimizer': 'Adam, weight_decay0', 'prior_weight': PRIOR_WEIGHT,
            'trainable': '22x5x33 task gate, both IN affine parameters and linear head',
            'gate': 'existing bounded residual STFT gate on raw124:562 before unchanged saved EA',
            'prior': 'mean crossproduct of centered class contrasts from five stratified training half splits',
            'regularizer': 'mean squared distance to initial material/shuffled/zero gate, same weight',
            'selection': 'ordinary TvalCE over shared fallback, epoch0 and all60epochs; all arms equal budget'},
        'source_transfer': {'arms': SOURCE_ARMS, 'eta_grid': MIXES, 'gain_grid': GAINS,
            'distance': 'three axes: M log-spectrum shape, centered class ERD spatial-time pattern, six rest metrics',
            'axis_scale': 'median positive between-person distance; average three standardized axis distances',
            'weights': 'softmax negative distance, temperature1 fixed; shuffled permutes same8 matched weights',
            'covariance': 'T-only congruence maps source overall mean to recipient mean, then class covariance convex mixture',
            'selection': 'minimum TvalCE jointly over same eta/gain grid per arm; eta0 is personal M baseline'},
        'state_transfer': {'arms': STATE_ARMS, 'strength_grid': STRENGTHS,
            'operation': 'log-Euclidean location/scatter matching before existing SPDNorm, toward personal Ttrain statistics',
            'material': 'training-half reliable class contrasts determine four window-specific strengths',
            'validation': 'unlabeled Tval batch estimates validation domain statistics',
            'test': 'unlabeled all288 E trials estimate E domain statistics, no E labels',
            'scope': 'TSMNet-inspired local log-domain adaptation; local SPDNorm differs from original AIRM normalization'},
        'secondary': 'each parameter/state method also calibrated with same existing personal raw M score, gain grid fixed',
        'joint': 'three selected family probabilities, simplex step.25 with15 choices, TvalCE per person/condition; ordinary/material/shuffled use same search',
        'statistics': 'nine people, exact512signflips; within-family Holm and global Holm across21 registered comparisons',
        'report_source': 'paper_v21 sections4.1/4.2/4.4/4.5 and individual report session sensitivity',
        'rest': 'native T pre-cue1s250Hz for six report metrics and native4-40Hz ERD only; deep input unchanged',
        'scope': 'exploratory fixed seed42; historical E inspected, all current T selections frozen before E labels',
        'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in sources},
    }
    write_json(OUT / 'protocol.json', protocol)
    model = shared_model()
    inputs = [ROOT / parent['checkpoint'], POWER / 'protocol.json']
    records, all_weights = {}, []
    maximum_error = 0.
    for subject in SUBJECTS:
        started = time.time()
        values, labels = load_T(subject)
        calibration_path = POWER / f'S{subject:02d}_calibration.npz'
        calibration = dict(np.load(calibration_path))
        training, validation, ea = (calibration[k] for k in ('training', 'validation', 'ea'))
        assert not np.intersect1d(training, validation).size
        np.testing.assert_array_equal(np.sort(np.r_[training, validation]), np.arange(288))
        np.testing.assert_array_equal(labels, calibration['labels'])
        frequencies, psd = window_psd(values[..., 124:562], 128, OFFICIAL_STARTS)
        log_power = np.log(np.maximum(band_power(psd, frequencies, CENTERS), 1e-30))
        first_patterns, second_patterns = [], []
        for repeat in range(5):
            first, second = split_halves(training, labels, SEED + subject + 100 * repeat)
            first_patterns.append(class_maps(log_power[first], labels[first])[1])
            second_patterns.append(class_maps(log_power[second], labels[second])[1])
        reliable, initial = material_initialization(np.stack(first_patterns), np.stack(second_patterns))
        shuffled = np.random.default_rng(10000 + subject).permutation(initial.ravel()).reshape(initial.shape)
        np.testing.assert_array_equal(np.sort(initial.ravel()), np.sort(shuffled.ravel()))
        raw_rest, filtered_rest, native_task = native_T(subject, labels)
        rest_metrics = rest_profile(raw_rest, training, float(calibration['peak']))
        peak = float(rest_metrics['iaf_hz'])
        native_frequency, native_psd = window_psd(native_task, 250, NATIVE_STARTS)
        task_mu = band_power(native_psd, native_frequency, [peak])[:, 0]
        rest_frequency2, rest_psd2 = window_psd(filtered_rest, 250, np.array([0]))
        rest_mu = band_power(rest_psd2, rest_frequency2, [peak])[:, 0]
        erd = np.stack([10 * np.log10(task_mu[training[labels[training] == c]].mean(0)
                                      / rest_mu[training[labels[training] == c]].mean(0)) for c in range(4)])
        cov, means, spectrum, basis = measure(values[..., 124:562], labels, training)
        score = spectral_score(cov, basis, spectrum)
        scale = max(float(score[training].std()), 1e-12)
        earlier = dict(np.load(SPECTRUM / f'S{subject:02d}_measurement.npz'))
        np.testing.assert_allclose(spectrum, earlier['personal'], atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(basis, earlier['basis'], atol=1e-8, rtol=1e-8)
        latent, probability = latent_values(model, values, ea)
        error = float(np.abs(probability - calibration['baseline']).max())
        maximum_error = max(maximum_error, error)
        np.testing.assert_allclose(probability, calibration['baseline'], atol=3e-6, rtol=3e-6)
        logs = matrix_function(latent.astype(np.float64), 'log')
        first, second = split_halves(training, labels, SEED + subject)
        half_patterns = []
        for indices in (first, second):
            class_mean = np.stack([logs[indices[labels[indices] == c]].mean(0) for c in range(4)])
            half_patterns.append(class_mean - class_mean.mean(0))
        reliability = np.maximum((half_patterns[0] * half_patterns[1]).sum((0, 2, 3)), 0)
        state_weight = reliability / max(float(reliability.max()), 1e-12)
        state_shuffled = np.random.default_rng(20000 + subject).permutation(state_weight)
        all_weights.append(state_weight)
        np.savez(OUT / f'S{subject:02d}_material.npz', training=training, validation=validation,
                 labels=labels, ea=ea, initial=initial, shuffled=shuffled, reliable=reliable,
                 spectrum=spectrum, basis=basis, means=means, score_scale=scale, score_T=score / scale,
                 erd=erd, rest_metrics=np.array([rest_metrics[k] for k in METRICS]),
                 latent=latent, base_T=probability, state_weight=state_weight, state_shuffled=state_shuffled)
        records[f'S{subject:02d}'] = {'rest': rest_metrics, 'training_n': len(training), 'validation_n': len(validation),
            'base_replay_error': error, 'state_weight': state_weight.tolist(), 'seconds': round(time.time() - started, 2)}
        inputs.extend([calibration_path, SPECTRUM / f'S{subject:02d}_measurement.npz',
                       DATA / f'BCIC_S{subject:02d}_T.mat', DATA / f'BCIC_S{subject:02d}_E.mat', RAW / f'A{subject:02d}T.mat'])
        print('prepare', f'S{subject:02d}', records[f'S{subject:02d}'], flush=True)
    source_distances()
    np.save(OUT / 'state_weights.npy', np.stack(all_weights))
    inputs.extend(sorted(OUT.glob('*_material.npz')))
    inputs.extend([OUT / 'source_distances.npz', OUT / 'state_weights.npy'])
    write_json(OUT / 'input_sha256.json', {str(p): digest(p) for p in inputs})
    write_json(OUT / 'prepared.json', {'subjects': records, 'base_replay_max_error': maximum_error})


def source_distances():
    items = [item for _, item in training_items()]
    spectra = np.stack([np.log(item['spectrum']) for item in items])
    spectra -= spectra.mean(-1, keepdims=True)
    space = np.stack([item['erd'] - item['erd'].mean(0) for item in items])
    space /= np.maximum(np.sqrt((space ** 2).mean((1, 2, 3), keepdims=True)), 1e-12)
    rest = np.stack([item['rest_metrics'] for item in items])
    rest = (rest - rest.mean(0)) / np.maximum(rest.std(0), 1e-12)
    distances, scales = [], []
    for features in (spectra, space, rest):
        differences = features[:, None] - features[None]
        distance = np.sqrt((differences.reshape(9, 9, -1) ** 2).mean(-1))
        scale = np.median(distance[distance > 0])
        distances.append(distance / scale)
        scales.append(scale)
    np.savez(OUT / 'source_distances.npz', spectrum=distances[0], space=distances[1], rest=distances[2], scales=scales)


class PersonalTransfer(torch.nn.Module):
    def __init__(self, material):
        super().__init__()
        self.matt = shared_model()
        for name, parameter in self.matt.named_parameters():
            parameter.requires_grad_(name.startswith(('In1.', 'In2.', 'linear.')))
        self.gate = TimeFrequencyGate().cuda()
        self.register_buffer('ea', torch.tensor(material['ea'], dtype=torch.float64, device='cuda'))

    def forward(self, values):
        # 物理电极空间的个人门控先作用于任务段，再使用原共享模型的EA。
        task = self.gate(values[:, None, :, 124:562])[:, 0]
        adjusted = torch.cat((values[..., :124], task), dim=-1)
        aligned = torch.matmul(self.ea, adjusted).float()
        return self.matt(aligned[:, None])


def transfer_probability(model, tensor):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(tensor[s:s + 128]).softmax(1).cpu()
                          for s in range(0, len(tensor), 128)]).numpy()


def train(benchmark=False):
    check_frozen()
    torch.set_num_threads(4)
    selections = {}
    for subject, material in training_items():
        values, labels = load_T(subject)
        training, validation = material['training'], material['validation']
        tensor = torch.tensor(values, dtype=torch.float64, device='cuda')
        target = torch.tensor(labels, device='cuda')
        for arm in PARAMETER_ARMS:
            tag = f'S{subject:02d}_{arm}'
            path = OUT / f'{tag}_training.json'
            if path.exists() and not benchmark:
                selections[tag] = json.loads(path.read_text())
                assert digest(OUT / f'{tag}.pt') == selections[tag]['checkpoint_sha256']
                continue
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            model = PersonalTransfer(material).eval()
            baseline = transfer_probability(model, tensor[validation])
            np.testing.assert_allclose(baseline, material['base_T'][validation], atol=3e-6, rtol=3e-6)
            best_loss, best_epoch = loss(baseline, labels[validation]), -1
            best_state = copy.deepcopy(model.state_dict())
            prior = np.zeros_like(material['initial']) if arm == 'free' else material['initial' if arm == 'material' else 'shuffled']
            prior = torch.tensor(prior, device='cuda')
            with torch.no_grad():
                model.gate.logit.copy_(prior)
            initial = transfer_probability(model, tensor[validation])
            initial_loss = loss(initial, labels[validation])
            if initial_loss < best_loss - 1e-7:
                best_loss, best_epoch, best_state = initial_loss, 0, copy.deepcopy(model.state_dict())
            optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE)
            order_rng = np.random.default_rng(SEED)
            curve = [[0, initial_loss, float((initial.argmax(1) == labels[validation]).mean())]]
            started = time.time()
            for epoch in range(1, (3 if benchmark else EPOCHS) + 1):
                # 保持共享SPDNorm统计与dropout的推理状态，仅学习指定个人参数。
                model.eval()
                order = order_rng.permutation(training)
                for start in range(0, len(order), 128):
                    index = order[start:start + 128]
                    objective = F.cross_entropy(model(tensor[index]), target[index])
                    objective = objective + PRIOR_WEIGHT * (model.gate.logit - prior).square().mean()
                    assert torch.isfinite(objective), (tag, epoch)
                    optimizer.zero_grad()
                    objective.backward()
                    optimizer.step()
                probability = transfer_probability(model, tensor[validation])
                validation_loss = loss(probability, labels[validation])
                curve.append([epoch, validation_loss, float((probability.argmax(1) == labels[validation]).mean())])
                if validation_loss < best_loss - 1e-7:
                    best_loss, best_epoch, best_state = validation_loss, epoch, copy.deepcopy(model.state_dict())
            elapsed = time.time() - started
            if benchmark:
                write_json(OUT / 'benchmark.json', {'epochs': 3, 'seconds': elapsed,
                    'projected_27x60_seconds': elapsed * EPOCHS * 27 / 3,
                    'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                    'baseline_error': float(np.abs(baseline - material['base_T'][validation]).max())})
                print('benchmark', json.loads((OUT / 'benchmark.json').read_text()), flush=True)
                return
            model.load_state_dict(best_state)
            probability = transfer_probability(model, tensor[validation])
            assert abs(loss(probability, labels[validation]) - best_loss) < 2e-6
            torch.save(best_state, OUT / f'{tag}.pt')
            np.save(OUT / f'{tag}_validation.npy', probability)
            selections[tag] = {'arm': arm, 'epoch': best_epoch, 'val_loss': best_loss,
                'curve': curve, 'seconds': elapsed, 'checkpoint_sha256': digest(OUT / f'{tag}.pt')}
            write_json(path, selections[tag])
            print('trained', tag, 'epoch', best_epoch, 'valCE', round(best_loss, 5), 'seconds', round(elapsed, 1), flush=True)
    assert len(selections) == 27
    write_json(OUT / 'training_complete.json', selections)


def source_scores(subject, material, covariances, arm, eta):
    if eta == 0:
        return spectral_score(covariances, material['basis'], material['spectrum']) / material['score_scale']
    distances = np.load(OUT / 'source_distances.npz')
    if arm in ('uniform',):
        weights = np.ones(8) / 8
    else:
        keys = ('spectrum', 'space', 'rest')
        distance = sum(distances[k][subject - 1] for k in keys) / 3
        if arm.endswith('_only'):
            distance = distances[arm.removesuffix('_only')][subject - 1]
        weights = softmax(-np.delete(distance, subject - 1))
        if arm == 'shuffled':
            weights = np.random.default_rng(30000 + subject).permutation(weights)
    target_mean = material['means'].mean(0)
    target_root = matrix_function(target_mean, .5)
    borrowed = np.zeros_like(material['means'])
    for weight, source in zip(weights, [d for s, d in training_items() if s != subject]):
        transform = target_root @ matrix_function(source['means'].mean(0), -.5)
        borrowed += weight * (transform @ source['means'] @ transform.T)
    means = (1 - eta) * material['means'] + eta * borrowed
    spectra, bases = zip(*[eigh(means[b], means[a]) for a, b in PAIRS])
    return spectral_score(covariances, np.stack(bases), np.stack(spectra)) / material['score_scale']


def state_covariances(material, target_cov, arm, strength):
    if strength == 0:
        return target_cov.copy()
    training_logs = matrix_function(material['latent'][material['training']].astype(np.float64), 'log')
    logs = matrix_function(target_cov.astype(np.float64), 'log')
    training_mean, target_mean = training_logs.mean(0), logs.mean(0)
    train_sd = np.sqrt(((training_logs - training_mean) ** 2).mean((0, 2, 3)))
    target_sd = np.sqrt(((logs - target_mean) ** 2).mean((0, 2, 3)))
    weights = np.ones(len(train_sd))
    if arm == 'material':
        weights = material['state_weight']
    elif arm == 'shuffled':
        weights = material['state_shuffled']
    elif arm == 'pooled':
        weights = np.delete(np.load(OUT / 'state_weights.npy'), material['subject'] - 1, axis=0).mean(0)
    # 每个窗口沿同一log-Euclidean仿射变换匹配无标签均值和散布。
    ratio = train_sd / np.maximum(target_sd, 1e-12)
    matched = training_mean + (logs - target_mean) * ratio[None, :, None, None]
    adjusted = logs + strength * weights[None, :, None, None] * (matched - logs)
    return matrix_function(adjusted, 'exp').astype(np.float32)


def choose(curve):
    minimum = min(row['val_loss'] for row in curve)
    return next(row for row in curve if row['val_loss'] <= minimum + 1e-7)


def select():
    check_frozen()
    assert (OUT / 'training_complete.json').exists()
    assert not (OUT / 'selection.json').exists(), '选择已冻结，请继续evaluate'
    model = shared_model()
    selections = {'parameter': {}, 'source': {}, 'state': {}, 'joint': {}}
    replay_error = 0.
    for subject, material in training_items():
        material['subject'] = subject
        validation, labels = material['validation'], material['labels']
        base = material['base_T'][validation]
        score = material['score_T'][validation]
        for arm in PARAMETER_ARMS:
            probability = np.load(OUT / f'S{subject:02d}_{arm}_validation.npy')
            curve = [{'gain': gain, 'val_loss': loss(revised_probability(probability, score, gain), labels[validation])}
                     for gain in GAINS]
            selections['parameter'][f'S{subject:02d}_{arm}'] = {'selected': choose(curve), 'curve': curve}
        values, _ = load_T(subject)
        cov = covariance(values[validation, :, 124:562])
        for arm in SOURCE_ARMS:
            curve = []
            for eta in MIXES:
                scores = source_scores(subject, material, cov, arm, eta)
                for gain in GAINS:
                    curve.append({'eta': eta, 'gain': gain,
                                  'val_loss': loss(revised_probability(base, scores, gain), labels[validation])})
            selected = choose(curve)
            selections['source'][f'S{subject:02d}_{arm}'] = {'selected': selected, 'curve': curve}
            scores = source_scores(subject, material, cov, arm, selected['eta'])
            np.save(OUT / f'S{subject:02d}_source_{arm}_validation.npy', revised_probability(base, scores, selected['gain']))
        for arm in STATE_ARMS:
            curve = []
            for strength in STRENGTHS:
                covariances = state_covariances(material, material['latent'][validation], arm, strength)
                probability = base if strength == 0 else covariance_prediction(model, covariances)
                for gain in GAINS:
                    curve.append({'strength': strength, 'gain': gain,
                                  'val_loss': loss(revised_probability(probability, score, gain), labels[validation])})
                np.save(OUT / f'S{subject:02d}_state_{arm}_{strength}_validation.npy', probability)
            selections['state'][f'S{subject:02d}_{arm}'] = {'selected': choose(curve), 'curve': curve,
                'without_spectrum': choose([row for row in curve if row['gain'] == 0])}
        for arm, parameter_arm, source_arm, state_arm in (
                ('ordinary', 'free', 'uniform', 'ordinary'),
                ('material', 'material', 'matched', 'material'),
                ('shuffled', 'shuffled', 'shuffled', 'shuffled')):
            gain = selections['parameter'][f'S{subject:02d}_{parameter_arm}']['selected']['gain']
            parameter_probability = revised_probability(
                np.load(OUT / f'S{subject:02d}_{parameter_arm}_validation.npy'), score, gain)
            source_probability = np.load(OUT / f'S{subject:02d}_source_{source_arm}_validation.npy')
            selected = selections['state'][f'S{subject:02d}_{state_arm}']['selected']
            state_probability = revised_probability(
                np.load(OUT / f'S{subject:02d}_state_{state_arm}_{selected["strength"]}_validation.npy'),
                score, selected['gain'])
            components = (parameter_probability, source_probability, state_probability)
            curve = [{'weights': weights, 'val_loss': loss(sum(w * p for w, p in zip(weights, components)), labels[validation])}
                     for weights in JOINT_WEIGHTS]
            selected = choose(curve)
            selections['joint'][f'S{subject:02d}_{arm}'] = {'selected': selected, 'curve': curve}
            np.save(OUT / f'S{subject:02d}_joint_{arm}_validation.npy',
                    sum(w * p for w, p in zip(selected['weights'], components)))
        # 零强度状态适配与原共享预测保持一致。
        replay = covariance_prediction(model, material['latent'][validation])
        replay_error = max(replay_error, float(np.abs(replay - base).max()))
        np.testing.assert_allclose(replay, base, atol=3e-6, rtol=3e-6)
        print('selected all three families', f'S{subject:02d}', flush=True)
    write_json(OUT / 'selection.json', selections)
    frozen = [OUT / 'selection.json', OUT / 'training_complete.json', *sorted(OUT.glob('*.pt')),
              *sorted(OUT.glob('*_validation.npy'))]
    write_json(OUT / 'selection_sha256.json', {str(p): digest(p) for p in frozen})
    write_json(OUT / 'selection_verification.json', {'all9_selected_before_E_labels': True,
                                                   'latent_replay_max_error': replay_error})


def paired_summary(outputs, labels, comparisons):
    result = {'methods': {name: summary(probability, labels) for name, probability in outputs.items()}, 'comparisons': {}}
    signs = np.array(list(itertools.product((-1., 1.), repeat=9)))
    for left, right in comparisons:
        difference = ((outputs[left].argmax(1) == labels).astype(float)
                      - (outputs[right].argmax(1) == labels)).reshape(9, 288).mean(1)
        p = float((np.abs((signs * difference).mean(1)) >= abs(difference.mean()) - 1e-12).mean())
        result['comparisons'][f'{left}_vs_{right}'] = {'delta_pp': 100 * float(difference.mean()),
            'subject_delta_pp': (100 * difference).tolist(), 'signflip_p': p}
    previous = 0.
    ordered = sorted(result['comparisons'], key=lambda key: result['comparisons'][key]['signflip_p'])
    for rank, key in enumerate(ordered):
        previous = max(previous, min(1., (len(ordered) - rank) * result['comparisons'][key]['signflip_p']))
        result['comparisons'][key]['Holm_p'] = previous
    return result


def evaluate():
    check_frozen()
    for name, expected in json.loads((OUT / 'selection_sha256.json').read_text()).items():
        assert digest(Path(name)) == expected, name
    selections = json.loads((OUT / 'selection.json').read_text())
    model = shared_model()
    families = {'parameter': {}, 'source': {}, 'state': {}, 'joint': {}}
    all_labels, replay_error = [], 0.
    spectrum_selection = json.loads((SPECTRUM / 'selection.json').read_text())
    for subject, material in training_items():
        material['subject'] = subject
        data = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat', variable_names=['x_test', 'y_test'])
        values = data['x_test'].astype(np.float64)
        labels = data['y_test'].reshape(-1).astype(np.int64)
        np.testing.assert_array_equal(np.bincount(labels), [72] * 4)
        all_labels.append(labels)
        latent, base = latent_values(model, values, material['ea'])
        earlier = np.load(SPECTRUM / f'S{subject:02d}_predictions.npz')
        np.testing.assert_allclose(base, earlier['baseline'], atol=3e-6, rtol=3e-6)
        cov = covariance(values[..., 124:562])
        score = spectral_score(cov, material['basis'], material['spectrum']) / material['score_scale']
        gain = spectrum_selection[f'S{subject:02d}_personal']['gain']
        personal = revised_probability(base, score, gain)
        np.testing.assert_allclose(personal, earlier['personal'], atol=3e-6, rtol=3e-6)
        current = {family: {'shared': base, 'personal_spectrum': personal} for family in families}
        tensor = torch.tensor(values, dtype=torch.float64, device='cuda')
        for arm in PARAMETER_ARMS:
            adapter = PersonalTransfer(material).eval()
            adapter.load_state_dict(torch.load(OUT / f'S{subject:02d}_{arm}.pt', weights_only=True))
            probability = transfer_probability(adapter, tensor)
            current['parameter'][arm] = probability
            selected = selections['parameter'][f'S{subject:02d}_{arm}']['selected']
            current['parameter'][arm + '_spectrum'] = revised_probability(probability, score, selected['gain'])
            training_values, _ = load_T(subject)
            validation = material['validation']
            replay = transfer_probability(adapter, torch.tensor(training_values[validation], dtype=torch.float64, device='cuda'))
            reference = np.load(OUT / f'S{subject:02d}_{arm}_validation.npy')
            replay_error = max(replay_error, float(np.abs(replay - reference).max()))
            np.testing.assert_allclose(replay, reference, atol=3e-6, rtol=3e-6)
        for arm in SOURCE_ARMS:
            selected = selections['source'][f'S{subject:02d}_{arm}']['selected']
            scores = source_scores(subject, material, cov, arm, selected['eta'])
            current['source'][arm] = revised_probability(base, scores, selected['gain'])
        for arm in STATE_ARMS:
            record = selections['state'][f'S{subject:02d}_{arm}']
            for suffix, selected in (('', record['without_spectrum']), ('_spectrum', record['selected'])):
                adjusted = state_covariances(material, latent, arm, selected['strength'])
                probability = base if selected['strength'] == 0 else covariance_prediction(model, adjusted)
                current['state'][arm + suffix] = revised_probability(probability, score, selected['gain'])
        for arm, parameter_arm, source_arm, state_arm in (
                ('ordinary', 'free_spectrum', 'uniform', 'ordinary_spectrum'),
                ('material', 'material_spectrum', 'matched', 'material_spectrum'),
                ('shuffled', 'shuffled_spectrum', 'shuffled', 'shuffled_spectrum')):
            weights = selections['joint'][f'S{subject:02d}_{arm}']['selected']['weights']
            components = (current['parameter'][parameter_arm], current['source'][source_arm], current['state'][state_arm])
            current['joint'][arm] = sum(w * p for w, p in zip(weights, components))
        payload = {'labels': labels}
        for family, methods in current.items():
            for name, probability in methods.items():
                assert np.isfinite(probability).all()
                np.testing.assert_allclose(probability.sum(1), 1., atol=2e-6)
                families[family].setdefault(name, []).append(probability)
                payload[f'{family}_{name}'] = probability
        np.savez(OUT / f'S{subject:02d}_predictions.npz', **payload)
        print('evaluated', f'S{subject:02d}', flush=True)
    comparisons = {
        'parameter': [('material', 'shared'), ('material', 'free'), ('material', 'shuffled'),
                      ('material_spectrum', 'personal_spectrum'), ('material_spectrum', 'free_spectrum'),
                      ('material_spectrum', 'shuffled_spectrum')],
        'source': [('matched', control) for control in ('shared', 'personal_spectrum', 'uniform', 'shuffled')],
        'state': [('material', control) for control in ('shared', 'ordinary', 'shuffled', 'pooled')]
                 + [('material_spectrum', control) for control in ('personal_spectrum', 'ordinary_spectrum', 'shuffled_spectrum')],
        'joint': [('material', control) for control in ('shared', 'personal_spectrum', 'ordinary', 'shuffled')],
    }
    labels = np.concatenate(all_labels)
    results = {'protocol': json.loads((OUT / 'protocol.json').read_text())}
    for family, outputs in families.items():
        probabilities = {name: np.concatenate(parts) for name, parts in outputs.items()}
        results[family] = paired_summary(probabilities, labels, comparisons[family])
    all_comparisons = [row for family in families for row in results[family]['comparisons'].values()]
    previous = 0.
    for rank, row in enumerate(sorted(all_comparisons, key=lambda r: r['signflip_p'])):
        previous = max(previous, min(1., (len(all_comparisons) - rank) * row['signflip_p']))
        row['global_Holm21_p'] = previous
    write_json(OUT / 'report_guided_transfer.json', results)
    check_frozen()
    write_json(OUT / 'verification.json', {'subjects': 9, 'seed': SEED, 'all_T_choices_frozen_before_current_E': True,
        'parameter_validation_replay_max_error': replay_error, 'finite_normalized_probabilities': True,
        'sources_and_inputs_sha256_valid': True, 'training_runs': 27})
    for family in families:
        print(family, {name: round(row['accuracy'] * 100, 3) for name, row in results[family]['methods'].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('prepare', 'benchmark', 'train', 'select', 'evaluate'), required=True)
    parser.add_argument('--seed', type=int, choices=(42,), default=42)
    arguments = parser.parse_args()
    torch.set_num_threads(4)
    if arguments.stage == 'benchmark':
        train(benchmark=True)
    else:
        globals()[arguments.stage]()


if __name__ == '__main__':
    main()
