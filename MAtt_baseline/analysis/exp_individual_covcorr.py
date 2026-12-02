"""九人原版 MAtt seed42：E2R 协方差的分数阶相关化及本人/错配对照。

prepare 固定预热50轮、只测T252；train 同预热继续到350轮；
evaluate 在45项T选择全部冻结后读取E标签。不要与共享脚本同进程导入。
"""
import argparse
import copy
import json
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat

import covcorr_geometry as geometry
import exp_individual_csp_init as original

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'MAtt_baseline/results/individual_covcorr_geometry'
SUBJECTS = tuple(range(1, 10))
ARMS = geometry.ARMS
SOURCES = [Path(__file__), Path(geometry.__file__), Path(original.__file__),
           *sorted((original.UPSTREAM / 'mAtt').glob('*.py'))]
RAW = [original.DATA / f'BCIC_S{s:02d}_T.mat' for s in SUBJECTS]


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def cpu_state(state):
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def audit_sources():
    protocol = read_json(OUT / 'protocol.json')
    assert protocol['source_sha256'] == geometry.source_hashes(SOURCES), 'Source changed since preparation'
    assert protocol['input_sha256'] == geometry.source_hashes(RAW), 'Training inputs changed'
    return protocol


def build():
    model = original.make_model(42)
    hook = geometry.CovCorrHook()
    model.ract1.register_forward_hook(hook)
    base = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=.1)
    return model, hook, base, original.MixOptimizer(base)


def fit(model, hook, optimizer, rng, values, labels, training, validation, start, stop, alpha, curve, best):
    tensor = torch.tensor(values[:, None], device='cuda')
    target = torch.tensor(labels, device='cuda')
    hook.alpha = float(alpha)
    for epoch in range(start, stop + 1):
        model.train()
        order = rng.permutation(training)
        total_loss = 0.
        for offset in range(0, len(order), 128):
            j = order[offset:offset + 128]
            loss = F.cross_entropy(model(tensor[j]), target[j])
            assert torch.isfinite(loss), f'Nonfinite training loss at epoch{epoch}'
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += float(loss.detach()) * len(j)
        model.eval()
        with torch.no_grad():
            logits = model(tensor[validation])
            ce = float(F.cross_entropy(logits, target[validation]))
            accuracy = float((logits.argmax(1) == target[validation]).float().mean())
        assert np.isfinite(ce)
        curve.append(dict(epoch=epoch, train_ce=total_loss / len(order), val_ce=ce, val_acc=accuracy))
        if ce < best['loss']:
            best = dict(loss=ce, epoch=epoch, state=cpu_state(model.state_dict()))
        if epoch % 100 == 0:
            print(f'epoch{epoch} bestCE={best["loss"]:.6f} bestEpoch={best["epoch"]}', flush=True)
    return best


def prepare():
    if (OUT / 'protocol.json').exists():
        audit_sources()
    else:
        geometry.write_json(OUT / 'protocol.json', dict(
            started_utc=now(), seed=42, subjects=list(SUBJECTS), arms=ARMS,
            data='official128Hz author124:562=438points; no extra EA; four classes, all9',
            split='upstream torch argsort class-tail 1/8; T252 train/T36 validation/E288',
            training='350 total epochs, Adam5e-4 wd.1, original zero-point MixOptimizer, bs128 including remainder',
            warmup='original alpha0 epochs1:50; measure fixed epoch50 (not val-selected) using only T252',
            resume='restore identical model, Adam, np.Generator and torch CPU/CUDA RNG at epoch50 for every arm',
            measurement='raw E2R window covariance; log relative diagonal vs Fisher-z offdiagonal correlation; '
                        '20 stratified trial splits, class-centered cross-half products / pooled within-class variance; '
                        'mean per coordinate, then group-level truncate0; alpha=(Sc+.01)/(Sp+Sc+.02)',
            formula='A=D^(-alpha/2) C D^(-alpha/2), D=diag(C); output=A*tr(C)/tr(A); alpha0 exact identity',
            controls='original0/fixed_half.5/correlation1/own; donor=next subject circular shift of same9 alphas',
            selection='minimum ordinary T36 CE every epoch including common warmup; warmup selection effective alpha0',
            inference='per-person model plus saved effective alpha; no E labels, auxiliary head, new ensemble or new seed',
            scope='exploratory, historically inspected E; new measurement inspired by earlier power and covariance differences '
                  'and CorAtt; heuristic alpha, not information fraction, optimal exponent, or full CorAtt reproduction; '
                  'learned components evolve after warmup, not anatomical electrodes; alpha<1 is invertible up to trace',
            source_sha256=geometry.source_hashes(SOURCES), input_sha256=geometry.source_hashes(RAW),
            environment=dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0)) ))
    for subject in SUBJECTS:
        tag = f'S{subject:02d}'
        if (OUT / f'{tag}_measurement.json').exists():
            continue
        start = time.perf_counter()
        values, labels, training, validation = original.load_training(subject)
        np.savez(OUT / f'{tag}_split.npz', training=training, validation=validation)
        model, hook, base, optimizer = build()
        rng, curve = np.random.default_rng(42), []
        best = fit(model, hook, optimizer, rng, values, labels, training, validation, 1, 50, 0., curve, dict(loss=float('inf')))
        bundle = dict(model=cpu_state(model.state_dict()), adam=copy.deepcopy(base.state_dict()),
                      numpy_rng=copy.deepcopy(rng.bit_generator.state), torch_rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state_all(), curve=curve, best=best,
                      warmup_seconds=time.perf_counter() - start)
        torch.save(bundle, OUT / f'{tag}_warmup.pt')
        hook.capture = True
        captured = []
        with torch.no_grad():
            for j in np.array_split(training, 2):
                model(torch.tensor(values[j, None], device='cuda'))
                captured.append(hook.latest.numpy().copy())
        cov = np.concatenate(captured)
        measurement = geometry.measure_alpha(cov, labels[training])
        np.savez(OUT / f'{tag}_measurement.npz', covariance=cov, indices=training, labels=labels[training])
        geometry.write_json(OUT / f'{tag}_measurement.json', measurement)
        print(tag, 'prepared alpha', round(measurement['alpha'], 6), flush=True)
    paths = [OUT / f'S{s:02d}_{suffix}' for s in SUBJECTS
             for suffix in ('warmup.pt', 'measurement.json', 'measurement.npz', 'split.npz')]
    geometry.write_json(OUT / 'prepared_manifest.json', dict(created_utc=now(), sha256=geometry.source_hashes(paths)))


def audit_prepared():
    audit_sources()
    expected = read_json(OUT / 'prepared_manifest.json')['sha256']
    assert geometry.source_hashes([ROOT / p for p in expected]) == expected


def train(arm):
    audit_prepared()
    assert not (OUT / 'freeze.json').exists(), 'All choices already frozen'
    own = [read_json(OUT / f'S{s:02d}_measurement.json')['alpha'] for s in SUBJECTS]
    alphas = geometry.arm_alphas(arm, own)
    for subject, alpha in zip(SUBJECTS, alphas):
        tag = f'S{subject:02d}_{arm}_s42'
        if (OUT / f'{tag}_selection.json').exists():
            continue
        start = time.perf_counter()
        bundle = torch.load(OUT / f'S{subject:02d}_warmup.pt', weights_only=False, map_location='cuda')
        values, labels, training, validation = original.load_training(subject)
        model, hook, base, optimizer = build()
        model.load_state_dict(bundle['model']); base.load_state_dict(bundle['adam'])
        rng = np.random.default_rng()
        rng.bit_generator.state = bundle['numpy_rng']
        torch.set_rng_state(bundle['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([v.cpu() for v in bundle['cuda_rng']])
        curve, best = copy.deepcopy(bundle['curve']), copy.deepcopy(bundle['best'])
        best = fit(model, hook, optimizer, rng, values, labels, training, validation, 51, 350, alpha, curve, best)
        effective = float(alpha) if best['epoch'] > 50 else 0.
        hook.alpha = effective
        model.load_state_dict(best['state'])
        probability = original.probabilities(model, torch.tensor(values[validation, None], device='cuda'))
        torch.save(cpu_state(model.state_dict()), OUT / f'{tag}.pt')
        np.save(OUT / f'{tag}_validation.npy', probability)
        geometry.write_json(OUT / f'{tag}_curve.json', curve)
        record = dict(subject=subject, arm=arm, seed=42, requested_alpha=float(alpha), effective_alpha=effective,
                      best_epoch=best['epoch'], val_ce=best['loss'], val_acc=float((probability.argmax(1) == labels[validation]).mean()),
                      continuation_seconds=time.perf_counter() - start, warmup_seconds=bundle['warmup_seconds'],
                      selected_utc=now(), checkpoint=f'{tag}.pt')
        geometry.write_json(OUT / f'{tag}_selection.json', record)
        print(tag, 'selected', record, flush=True)


def freeze():
    audit_prepared()
    paths = [OUT / f'S{s:02d}_{a}_s42{suffix}' for s in SUBJECTS for a in ARMS
             for suffix in ('.pt', '_selection.json', '_curve.json', '_validation.npy')]
    choices = {f'S{s:02d}_{a}': read_json(OUT / f'S{s:02d}_{a}_s42_selection.json') for s in SUBJECTS for a in ARMS}
    frozen = dict(created_utc=now(), choices=choices, source_sha256=geometry.source_hashes(SOURCES),
                  input_sha256=geometry.source_hashes(paths))
    if (OUT / 'freeze.json').exists():
        previous = read_json(OUT / 'freeze.json')
        for key in ('choices', 'source_sha256', 'input_sha256'):
            assert previous[key] == frozen[key]
    else:
        geometry.write_json(OUT / 'freeze.json', frozen)
    return choices


def evaluate():
    choices = freeze()  # All45 model choices on disk before opening any E label.
    result = dict(evaluation_started_utc=now(), arms={}, comparisons={}, validation_replay_max=0., historical_original_match={})
    saved = {}
    for subject in SUBJECTS:
        values, labels, _, validation = original.load_training(subject)
        # First replay all selected T models for this subject; choices for all9 already frozen.
        models = {}
        for arm in ARMS:
            tag = f'S{subject:02d}_{arm}_s42'
            model, hook, _, _ = build()
            model.load_state_dict(torch.load(OUT / f'{tag}.pt', weights_only=True))
            hook.alpha = choices[f'S{subject:02d}_{arm}']['effective_alpha']
            replay = original.probabilities(model, torch.tensor(values[validation, None], device='cuda'))
            expected = np.load(OUT / f'{tag}_validation.npy')
            np.testing.assert_allclose(replay, expected, atol=2e-6, rtol=2e-6)
            result['validation_replay_max'] = max(result['validation_replay_max'], float(np.max(np.abs(replay - expected))))
            models[arm] = model
        source = loadmat(original.DATA / f'BCIC_S{subject:02d}_E.mat', variable_names=['x_test', 'y_test'])
        xe = torch.tensor(source['x_test'][:, None, :, 124:562].astype(np.float32), device='cuda')
        ye = source['y_test'].reshape(-1).astype(np.int64)
        saved[f'S{subject:02d}_labels'] = ye
        for arm, model in models.items():
            p = original.probabilities(model, xe)
            saved[f'S{subject:02d}_{arm}'] = p
            if arm not in result['arms']:
                result['arms'][arm] = dict(per_subject={})
            result['arms'][arm]['per_subject'][f'S{subject:02d}'] = float((p.argmax(1) == ye).mean())
        old = np.load(original.OUT / f'S{subject:02d}_original_s42_test.npz')
        np.testing.assert_array_equal(old['labels'], ye)
        result['historical_original_match'][f'S{subject:02d}'] = dict(
            probability_max_difference=float(np.max(np.abs(old['probability'] - saved[f'S{subject:02d}_original']))),
            changed_predictions=int((old['probability'].argmax(1) != saved[f'S{subject:02d}_original'].argmax(1)).sum()))
    low, high = [1, 3, 4, 5], [0, 2, 6, 7, 8]
    for record in result['arms'].values():
        a = np.array(list(record['per_subject'].values()))
        record.update(accuracy=float(a.mean()), low4=float(a[low].mean()), high5=float(a[high].mean()),
                      kappa=float((a.mean() - .25) / .75))
    for ref in ('original', 'fixed_half', 'donor'):
        for arm in ARMS:
            if ref != arm:
                result['comparisons'][f'{arm}_vs_{ref}'] = geometry.paired_subjects(
                    list(result['arms'][ref]['per_subject'].values()), list(result['arms'][arm]['per_subject'].values()))
    np.savez(OUT / 'E_predictions.npz', **saved)
    geometry.write_json(OUT / 'results.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def check():
    checked = geometry.check_geometry()
    model = original.make_model(42).eval()
    x = torch.randn(4, 1, 22, 438, device='cuda')
    y = torch.arange(4, device='cuda')
    reference = model(x)
    F.cross_entropy(reference, y).backward()
    gradients = {k: p.grad.clone() for k, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    hook = geometry.CovCorrHook()
    handle = model.ract1.register_forward_hook(hook)
    actual = model(x)
    F.cross_entropy(actual, y).backward()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)
    for alpha in (.5, 1.):
        model.zero_grad(set_to_none=True)
        hook.alpha = alpha
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())
    handle.remove()
    checked.update(cuda=True, full_network_identity_forward_backward_exact=True, normalized_network_gradient_finite=True)
    geometry.write_json(OUT / 'check.json', checked)
    print(checked, flush=True)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value); stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('check', 'prepare', 'train', 'evaluate'), required=True)
    parser.add_argument('--seed', type=int, choices=(42,), default=42)
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    assert torch.cuda.is_available(), 'CUDA required; do not silently switch to CPU'
    torch.set_num_threads(4)
    original.use_batched(True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'individual_covcorr_geometry.log').open('a', encoding='utf-8') as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print(now(), args, flush=True)
            if args.stage == 'train':
                for arm in ([args.arm] if args.arm else ARMS):
                    train(arm)
            else:
                {'check': check, 'prepare': prepare, 'evaluate': evaluate}[args.stage]()


if __name__ == '__main__':
    main()
