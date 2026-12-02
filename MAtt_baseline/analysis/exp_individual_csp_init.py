"""逐人原版 MAtt 对照：训练折类协方差方向初始化及标签置换消融。

官方数据、438 点作者切片、T 内每类最后 1/8 验证、T→E。
仅在训练折估计 CSP。先完成全部验证选择，再由 evaluate 阶段读取 E。
"""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat
from scipy.linalg import eigh
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'reproduce' / 'official_matt_src'
sys.path.insert(0, str(UPSTREAM))
from mAtt import StiefelParameter
from mAtt.mAtt import mAtt_bci
from mAtt.optimizer import MixOptimizer
import mAtt.spd as spd

OUT = ROOT / 'MAtt_baseline' / 'results' / 'individual_csp_init'
DATA = ROOT / 'saved_data' / 'matt_official_data' / 'data' / 'BCICIV_2a_mat'
SUBJECTS = tuple(range(1, 10))
SEEDS = (42, 2024, 7)
ARMS = ('original', 'individual_csp', 'shuffled_csp')
EPOCHS = 350
ORIGINAL_LOG = spd.SPDTangentSpaceFunction
ORIGINAL_RECT = spd.SPDRectifiedFunction


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def symmetric(value):
    return (value + value.transpose(-1, -2)) / 2


def spectral_gradient(matrix, gradient, rectify=None):
    """向量化上游自定义 backward，保留其重根处理与梯度公式。"""
    vectors, spectrum, _ = torch.svd(matrix)
    gradient = symmetric(gradient)
    values = spectrum.log() if rectify is None else spectrum.clamp_min(rectify[0])
    derivative = spectrum.reciprocal() if rectify is None else (spectrum > rectify).to(matrix.dtype)
    vector_gradient = 2 * (gradient @ (vectors * values.unsqueeze(-2)))
    diagonal = derivative * torch.diagonal(vectors.transpose(-1, -2) @ gradient @ vectors, dim1=-2, dim2=-1)
    difference = spectrum.unsqueeze(-1) - spectrum.unsqueeze(-2)
    reciprocal = difference.reciprocal().masked_fill(difference == 0, 0)
    middle = reciprocal.transpose(-1, -2) * (vectors.transpose(-1, -2) @ vector_gradient)
    return vectors @ (symmetric(middle) + torch.diag_embed(diagonal)) @ vectors.transpose(-1, -2)


class BatchedLog(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix):
        ctx.save_for_backward(matrix)
        vectors, spectrum, _ = torch.svd(matrix)
        return (vectors * spectrum.log().unsqueeze(-2)) @ vectors.transpose(-1, -2)

    @staticmethod
    def backward(ctx, gradient):
        return spectral_gradient(ctx.saved_tensors[0], gradient)


class BatchedRect(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix, epsilon):
        ctx.save_for_backward(matrix, epsilon)
        vectors, spectrum, _ = torch.svd(matrix)
        return (vectors * spectrum.clamp_min(epsilon[0]).unsqueeze(-2)) @ vectors.transpose(-1, -2)

    @staticmethod
    def backward(ctx, gradient):
        matrix, epsilon = ctx.saved_tensors
        return spectral_gradient(matrix, gradient, epsilon), None


def use_batched(enabled):
    spd.SPDTangentSpaceFunction = BatchedLog if enabled else ORIGINAL_LOG
    spd.SPDRectifiedFunction = BatchedRect if enabled else ORIGINAL_RECT


def make_model(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = mAtt_bci(epochs=3).cuda()
    # 原版 signal2spd 内部硬编码 CPU，此处仅统一计算设备。
    model.ract1.signal2spd.dev = torch.device('cuda')
    return model


def check_equivalence():
    torch.manual_seed(42)
    errors = {}
    for name, original, batched in [('log', ORIGINAL_LOG, BatchedLog),
                                     ('rect', ORIGINAL_RECT, BatchedRect)]:
        for floor in (0.00001, 0.1):
            dtype = torch.float64 if name == 'log' else torch.float32
            vectors, _ = torch.linalg.qr(torch.randn(4, 18, 18, dtype=dtype, device='cuda'))
            eigenvalues = torch.linspace(floor, 2, 18, dtype=dtype, device='cuda')
            matrix = ((vectors * eigenvalues) @ vectors.transpose(-1, -2)).requires_grad_()
            epsilon = torch.tensor([1e-4], device='cuda', dtype=dtype)
            arguments = (matrix,) if name == 'log' else (matrix, epsilon)
            expected, actual = original.apply(*arguments), batched.apply(*arguments)
            gradient = torch.randn_like(matrix)
            reference_gradient = torch.autograd.grad(expected, matrix, gradient)[0]
            actual_gradient = torch.autograd.grad(actual, matrix, gradient)[0]
            tolerance = 1e-9 if name == 'log' else 2e-5
            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
            torch.testing.assert_close(actual_gradient, reference_gradient, atol=10 * tolerance, rtol=10 * tolerance)
            errors[f'{name}_{floor}'] = {
                'forward_max': float((expected - actual).abs().max()),
                'backward_relative': float((reference_gradient - actual_gradient).norm() / reference_gradient.norm()),
            }
    use_batched(False)
    original_model = make_model(42).eval()
    batched_model = copy.deepcopy(original_model)
    values = torch.randn(4, 1, 22, 438, device='cuda')
    labels = torch.arange(4, device='cuda')
    reference = original_model(values)
    F.cross_entropy(reference, labels).backward()
    use_batched(True)
    actual = batched_model(values)
    F.cross_entropy(actual, labels).backward()
    torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-4)
    gradient_errors = {}
    for (name, parameter), (_, expected_parameter) in zip(batched_model.named_parameters(), original_model.named_parameters()):
        torch.testing.assert_close(parameter.grad, expected_parameter.grad, atol=3e-4, rtol=3e-3)
        gradient_errors[name] = float((parameter.grad - expected_parameter.grad).norm() / expected_parameter.grad.norm().clamp_min(1e-12))
    started = time.time()
    model = make_model(42).train()
    F.cross_entropy(model(torch.randn(128, 1, 22, 438, device='cuda')),
                    torch.arange(128, device='cuda') % 4).backward()
    torch.cuda.synchronize()
    result = {'spectral': errors, 'network_forward_max': float((actual - reference).abs().max()),
              'network_gradient_relative': gradient_errors, 'batch128_seconds': time.time() - started}
    write_json(OUT / 'equivalence.json', result)
    print(json.dumps(result), flush=True)


def load_training(subject):
    source = loadmat(DATA / f'BCIC_S{subject:02d}_T.mat')
    values = source['x_train'][:, :, 124:562].astype(np.float32)
    labels = source['y_train'].reshape(-1).astype(np.int64)
    # 与作者 GetBci2a.split_train_valid_set(ratio=8) 同一排序与切分。
    ordered = torch.tensor(labels, dtype=torch.float32).argsort().numpy()
    per_class = ordered.reshape(4, 72)
    training, validation = per_class[:, :-9].reshape(-1), per_class[:, -9:].reshape(-1)
    assert len(set(training) & set(validation)) == 0
    assert sorted(np.concatenate([training, validation])) == list(range(288))
    return values, labels, training, validation


def spatial_directions(values, labels):
    """逐类广义 Rayleigh 商两端各二向量，共 16 个判别方向加 6 个补空间方向。"""
    centered = values.astype(np.float64) - values.mean(-1, keepdims=True)
    covariances = centered @ centered.transpose(0, 2, 1) / values.shape[-1]
    covariances /= np.trace(covariances, axis1=1, axis2=2)[:, None, None]
    directions = []
    for label in range(4):
        target = covariances[labels == label].mean(0)
        other = covariances[labels != label].mean(0)
        ridge = 0.05 * np.trace(target + other) / 22
        _, vectors = eigh(target, other + ridge * np.eye(22))
        directions.extend([vectors[:, -2:].T, vectors[:, :2].T])
    discriminant = np.concatenate(directions)
    discriminant /= np.linalg.norm(discriminant, axis=1, keepdims=True)
    _, singular, basis = np.linalg.svd(discriminant, full_matrices=True)
    assert singular[-1] > 1e-8, 'CSP directions are rank deficient'
    result = np.concatenate([discriminant, basis[16:]])
    assert np.linalg.matrix_rank(result) == 22
    return result.astype(np.float32)


def probabilities(model, values):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(values[start:start + 128]).softmax(1).cpu()
                          for start in range(0, len(values), 128)]).numpy()


def protocol():
    sources = [Path(__file__), *sorted((UPSTREAM / 'mAtt').glob('*.py'))]
    return {
        'subjects': SUBJECTS, 'seeds': SEEDS, 'arms': ARMS, 'epochs': EPOCHS,
        'data': 'official BCIC_S0X, 128Hz, slice124:562, no additional preprocessing',
        'split': 'author ratio8 T-class-tail holdout: training252, validation36; E288',
        'optimizer': 'upstream MixOptimizer(Adam), lr0.0005, weight_decay0.1, batch128 including remainder',
        'selection': 'minimum T-validation cross entropy every epoch',
        'hypothesis': 'training-only individual class spatial covariance directions improve per-subject MAtt',
        'control': 'shuffled_csp uses within-person permuted training labels with fixed permutation seed10000+subject',
        'csp': 'one-vs-rest, 0.05 relative ridge, 16 extreme directions + 6-dimensional orthogonal complement',
        'device': torch.cuda.get_device_name(0), 'scope': 'exploratory, historically inspected E',
        'portability': 'CPU-hardcoded covariance moved to CUDA; custom spectral operators batched with equivalence checks',
        'cohort_extension': 'all9 requested by user; reuse completed S01/S03/S06 weights; training equations and per-subject seeds identical',
        'pilot_manifest': 'pilot_three_subjects/protocol.json',
        'source_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
    }


def train():
    if not (OUT / 'equivalence.json').exists():
        check_equivalence()
    write_json(OUT / 'protocol.json', protocol())
    records = {}
    for subject in SUBJECTS:
        values, labels, training, validation = load_training(subject)
        np.savez(OUT / f'S{subject:02d}_split.npz', training=training, validation=validation)
        shuffled = np.random.default_rng(10000 + subject).permutation(labels[training])
        directions = {'individual_csp': spatial_directions(values[training], labels[training]),
                      'shuffled_csp': spatial_directions(values[training], shuffled)}
        np.savez(OUT / f'S{subject:02d}_directions.npz', **directions)
        tensor = torch.tensor(values[:, None], device='cuda')
        target = torch.tensor(labels, device='cuda')
        for seed in SEEDS:
            for arm in ARMS:
                tag = f'S{subject:02d}_{arm}_s{seed}'
                record_file = OUT / f'{tag}_training.json'
                if record_file.exists():
                    records[tag] = json.loads(record_file.read_text(encoding='utf-8'))
                    continue
                started = time.time()
                model = make_model(seed)
                if arm != 'original':
                    with torch.no_grad():
                        norms = model.conv1.weight.flatten(1).norm(dim=1)
                        model.conv1.weight.copy_(torch.tensor(directions[arm], device='cuda')[:, None, :, None]
                                                 * norms[:, None, None, None])
                optimizer = MixOptimizer(torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=0.1))
                rng = np.random.default_rng(seed)
                best_loss, best_state, best_epoch = float('inf'), None, None
                curve = []
                for epoch in range(EPOCHS):
                    model.train()
                    order = rng.permutation(training)
                    for start in range(0, len(order), 128):
                        index = order[start:start + 128]
                        loss = F.cross_entropy(model(tensor[index]), target[index])
                        if not torch.isfinite(loss):
                            raise RuntimeError(f'{tag} nonfinite loss at epoch{epoch + 1}')
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    model.eval()
                    with torch.no_grad():
                        output = model(tensor[validation])
                        validation_loss = float(F.cross_entropy(output, target[validation]))
                        validation_acc = float((output.argmax(1) == target[validation]).float().mean())
                    curve.append([epoch + 1, validation_loss, validation_acc])
                    if validation_loss < best_loss:
                        best_loss, best_epoch = validation_loss, epoch + 1
                        best_state = copy.deepcopy(model.state_dict())
                    if (epoch + 1) % 100 == 0:
                        print(tag, 'epoch', epoch + 1, 'val_loss', round(best_loss, 4), flush=True)
                model.load_state_dict(best_state)
                torch.save(best_state, OUT / f'{tag}.pt')
                probability = probabilities(model, tensor[validation])
                np.save(OUT / f'{tag}_validation.npy', probability)
                orthogonality = max(float((parameter.T @ parameter - torch.eye(parameter.shape[1], device='cuda')).norm())
                                    for parameter in model.parameters() if isinstance(parameter, StiefelParameter))
                record = {'subject': subject, 'seed': seed, 'arm': arm, 'best_epoch': best_epoch,
                          'val_loss': best_loss, 'val_acc': float((probability.argmax(1) == labels[validation]).mean()),
                          'orthogonality_error': orthogonality, 'seconds': time.time() - started, 'curve': curve}
                write_json(record_file, record)
                records[tag] = record
                print(tag, 'done', {key: value for key, value in record.items() if key != 'curve'}, flush=True)
    selection = {}
    for subject in SUBJECTS:
        for arm in ARMS:
            candidates = [f'S{subject:02d}_{arm}_s{seed}' for seed in SEEDS]
            selection[f'S{subject:02d}_{arm}'] = min(candidates, key=lambda tag: records[tag]['val_loss'])
    write_json(OUT / 'selection.json', selection)
    print('Training complete. Validation selections saved before E evaluation.', flush=True)


def paired(reference, actual, labels):
    correct_a, correct_b = reference.argmax(1) == labels, actual.argmax(1) == labels
    wins, losses = int((correct_b & ~correct_a).sum()), int((correct_a & ~correct_b).sum())
    difference = correct_b.astype(float) - correct_a.astype(float)
    rng = np.random.default_rng(42)
    bootstrap = difference[rng.integers(0, len(labels), size=(10000, len(labels)))].mean(1)
    return {'delta_pp': 100 * float(difference.mean()), 'wins': wins, 'losses': losses,
            'mcnemar_p': float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0,
            'paired_bootstrap95_pp': (100 * np.quantile(bootstrap, [0.025, 0.975])).tolist()}


def evaluate():
    selection = json.loads((OUT / 'selection.json').read_text(encoding='utf-8'))
    result = {'scope': 'nine-person exploratory T-to-E paired experiment', 'selection': selection,
              'per_run': {}, 'paired_same_seed': {}, 'validation_selected': {}}
    for subject in SUBJECTS:
        source = loadmat(DATA / f'BCIC_S{subject:02d}_E.mat')
        values = torch.tensor(source['x_test'][:, None, :, 124:562].astype(np.float32), device='cuda')
        labels = source['y_test'].reshape(-1).astype(np.int64)
        prediction = {}
        for arm in ARMS:
            for seed in SEEDS:
                tag = f'S{subject:02d}_{arm}_s{seed}'
                model = make_model(seed)
                model.load_state_dict(torch.load(OUT / f'{tag}.pt', weights_only=True))
                prediction[tag] = probabilities(model, values)
                np.savez(OUT / f'{tag}_test.npz', probability=prediction[tag], labels=labels)
                result['per_run'][tag] = float((prediction[tag].argmax(1) == labels).mean())
        for seed in SEEDS:
            reference = prediction[f'S{subject:02d}_original_s{seed}']
            for arm in ARMS[1:]:
                result['paired_same_seed'][f'S{subject:02d}_{arm}_s{seed}'] = paired(
                    reference, prediction[f'S{subject:02d}_{arm}_s{seed}'], labels)
        reference = prediction[selection[f'S{subject:02d}_original']]
        result['validation_selected'][f'S{subject:02d}'] = {
            arm: {'selected': selection[f'S{subject:02d}_{arm}'],
                  'accuracy': result['per_run'][selection[f'S{subject:02d}_{arm}']],
                  'paired_vs_original': paired(reference, prediction[selection[f'S{subject:02d}_{arm}']], labels)}
            for arm in ARMS}
        print(f'S{subject:02d}', json.dumps(result['validation_selected'][f'S{subject:02d}']), flush=True)
        write_json(OUT / 'individual_csp_init.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('check', 'train', 'evaluate'), required=True)
    parser.add_argument('--seed', type=int, default=42, choices=(42,), help='固定研究划分与自检种子，训练种子为42/2024/7')
    arguments = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('此配对实验使用 CUDA，与CPU历史读数分别登记')
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    use_batched(True)
    {'check': check_equivalence, 'train': train, 'evaluate': evaluate}[arguments.stage]()


if __name__ == '__main__':
    main()
