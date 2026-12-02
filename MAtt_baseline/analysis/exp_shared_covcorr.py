"""Shared d12/seed42 cov-correlation intervention; no E labels before all-arm freeze.

prepare = original warmup20 + raw ract1/itr measurement; train = paired epochs21:100;
evaluate = freeze all five T selections, replay val, then E; check = CPU-only audit.
"""
import argparse
import ast
import copy
import hashlib
import itertools
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import io

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
BASE = ROOT / 'MAtt_baseline'
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ROOT / 'preprocess'))
OUT = BASE / 'results/shared_covcorr_geometry'
DATA = ROOT / 'saved_data/matt_official_data/data/BCICIV_2a_mat'
ARMS = ('original', 'fixed_half', 'correlation', 'own', 'donor')
SUBJECTS = [f'S{i:02d}' for i in range(1, 10)]
ARGS = dict(n_classes=4, d_attn_in=20, d_attn_out=12, local_radius=6,
            anchor_stride=None, n_heads=1, dropout=0.3, conv2_separable=False)
SOURCES = [SCRIPT, SCRIPT.with_name('covcorr_geometry.py'),
           SCRIPT.with_name('exp_mixopt_d12.py'), ROOT / 'preprocess/alignment.py',
           BASE / 'utils/functions.py', BASE / 'utils/__init__.py',
           *[BASE / 'mAtt' / name for name in ('__init__.py', 'mAtt.py', 'spd.py', 'utils.py', 'optimizer.py')]]
RAW = [DATA / f'BCIC_S{s:02d}_{part}.mat' for s in range(1, 10) for part in ('T', 'E')]
REFERENCES = {'historical_shared_ensemble': BASE / 'results/report_guided_transfer/shared_ensemble_reference_predictions.npz',
              'historical_d12_pred42': BASE / 'results/mixopt_d12/pred_42.npz'}
TOL = 2e-6


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu(v) for v in value)
    return copy.deepcopy(value)


def audit(record):
    for key in ('sources', 'inputs'):
        expected = record[key]
        paths = [Path(p) if Path(p).is_absolute() else ROOT / p for p in expected]
        assert geometry.source_hashes(paths) == expected, f'Changed {key}; refusing stale artifacts'


def prepared():
    protocol = read_json(OUT / 'protocol.json')
    audit(protocol)
    audit(read_json(OUT / 'prepared_manifest.json'))
    return protocol


def seal(path, paths):
    geometry.write_json(path, dict(created_utc=now(), sources=geometry.source_hashes(SOURCES),
                                   inputs=geometry.source_hashes(paths)))


def load_signals():
    from alignment import compute_ea_matrix_from_numpy, apply_ea_to_numpy
    train, test, labels, matrices = [], [], [], []
    for s in range(1, 10):
        t = io.loadmat(DATA / f'BCIC_S{s:02d}_T.mat', variable_names=['x_train', 'y_train'])
        e = io.loadmat(DATA / f'BCIC_S{s:02d}_E.mat', variable_names=['x_test'])
        xt, xe = (np.asarray(v, dtype=np.float64) for v in (t['x_train'], e['x_test']))
        y = np.asarray(t['y_train']).reshape(-1).astype(np.int64)
        assert xt.shape == xe.shape == (288, 22, 562)
        np.testing.assert_array_equal(np.bincount(y, minlength=4), [72] * 4)
        x = np.concatenate([xt, xe], 0)
        ea = compute_ea_matrix_from_numpy(x)
        h = apply_ea_to_numpy(x, ea).astype(np.float32)
        train.append(h[:288]); test.append(h[288:]); labels.append(y); matrices.append(ea)
    rng = np.random.default_rng(42)
    idx = rng.permutation(2592)
    return dict(x=np.concatenate(train), xe=np.concatenate(test), y=np.concatenate(labels),
                sb=np.repeat(np.arange(9, dtype=np.int64), 288), ea=np.stack(matrices),
                itr=idx[388:], iva=idx[:388]), rng


def model():
    from utils.functions import build_matt_model
    assert torch.cuda.is_available(), 'CUDA required for experiment stages; check is CPU-only'
    net = build_matt_model(192, 96, ARGS).cuda()
    hook = geometry.CovCorrHook()  # Plain callable: never register as a model submodule.
    handle = net.ract1.register_forward_hook(hook)
    return net, hook, handle


def optimizer(net):
    from mAtt.optimizer import MixOptimizer
    base = torch.optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=5e-4, weight_decay=0.02)
    return base, MixOptimizer(base)


def set_alpha(hook, alpha, subjects):
    hook.alpha = alpha[subjects] if torch.is_tensor(alpha) else alpha


@torch.no_grad()
def predict(net, hook, x, subjects, alpha, batch=128):
    net.eval()
    values = []
    for i in range(0, len(x), batch):
        set_alpha(hook, alpha, subjects[i:i + batch])
        values.append(net(torch.as_tensor(x[i:i + batch], device='cuda').unsqueeze(1)).cpu())
    return torch.cat(values).softmax(1).numpy()


def fit(net, hook, opt, rng, data, start, stop, alpha, history, best):
    xt, yt = torch.tensor(data['x']), torch.tensor(data['y'])
    sb = torch.as_tensor(data['sb'], device='cuda')
    iva, itr = data['iva'], data['itr']
    xv, yv = xt[iva].cuda().unsqueeze(1), yt[iva].cuda()
    for ep in range(start, stop + 1):
        net.train()
        pm = rng.permutation(itr)
        losses = []
        for i in range(0, len(pm) - 127, 128):
            j = pm[i:i + 128]
            set_alpha(hook, alpha, sb[j])
            loss = F.cross_entropy(net(xt[j].cuda().unsqueeze(1)), yt[j].cuda())
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach()))
        row = dict(epoch=ep, train_ce=float(np.mean(losses)), sampling_sha256=hashlib.sha256(pm.tobytes()).hexdigest())
        if ep % 5 == 0:
            net.eval()
            with torch.no_grad():
                set_alpha(hook, alpha, sb[iva])
                logits = net(xv)  # Same single 388-trial forward as exp_mixopt_d12.
                vl = float(F.cross_entropy(logits, yv))
            assert np.isfinite(vl), f'Nonfinite valCE at epoch {ep}'
            row['val_ce'] = vl
            if vl < best['loss']:
                best = dict(loss=vl, epoch=ep, state=cpu(net.state_dict()),
                            probs=logits.detach().cpu().softmax(1).numpy())
            print(f'epoch {ep:3d} valCE={vl:.7f} best={best["epoch"]}', flush=True)
        history.append(row)
    return best


def prepare():
    assert not (OUT / 'protocol.json').exists(), 'Preparation exists (possibly incomplete); do not overwrite'
    protocol = dict(started_utc=now(), seed=42, arms=ARMS, args=ARGS, subjects=SUBJECTS,
        data='official 128Hz 22x562; per-person transductive EA on all T+E signals; no E label decoding',
        split='default_rng(42).permutation(2592); iva=first388; itr=remaining2204; unstratified',
        training='100 epochs Adam lr5e-4 wd.02; batch128 drop_last; original zero-point MixOptimizer; valCE each5',
        warmup='original alpha0 epochs1:20; measurement strictly epoch20, NEVER validation-selected weights',
        resume='all arms restore epoch20 model/Adam/numpy Generator/torch CPU+all CUDA RNG; no dummy forward',
        optimizer_cache='MixOptimizer.state need not persist: overwritten from current parameters before every step',
        measurement='raw ract1 output [N,W,D,D], eval mode; measure_alpha per subject on itr ONLY, seed42',
        formula='D=diag(C); A=D^(-alpha/2) C D^(-alpha/2); C_alpha=A*tr(C)/tr(A); alpha0 exact identity',
        interface='covcorr_geometry: ARMS,normalize_covariance,CovCorrHook,measure_alpha,arm_alphas,write_json,source_hashes',
        alpha_rule='common measure_alpha heuristic; original0/fixed_half.5/correlation1/own/next-person np.roll(own,-1)',
        model_types={a: 'personalized_shared' if a in ('own', 'donor') else 'identity_agnostic_shared' for a in ARMS},
        selection='strict minimum TvalCE among epochs5:5:100; ties retain earlier; warmup winner effective_alpha=0',
        evaluation=f'all-five T choices and source/input hashes frozen on disk BEFORE E labels; val replay atol=rtol={TOL}',
        statistics='two-sided exhaustive 512 subject sign flips vs original/fixed_half/donor; unadjusted exploratory p',
        boundaries='single seed; E historically inspected; no new ensemble; alpha is a heuristic, not neural causality; '
                   'own vs donor/fixed isolates matching only within this intervention and budget; warmup selection can null treatment',
        historical_reference=dict(shared_accuracy_percent=64.9306, paths={k: str(v.relative_to(ROOT)) for k, v in REFERENCES.items()},
                                  role='existing full shared fusion and d12 pred42, contextual only; no checkpoint available in original script'),
        environment=dict(torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda),
        sources=geometry.source_hashes(SOURCES), inputs=geometry.source_hashes([*RAW, *REFERENCES.values()]))
    geometry.write_json(OUT / 'protocol.json', protocol)
    data, rng = load_signals()
    np.savez(OUT / 'prepared.npz', **data)
    torch.manual_seed(42)
    net, hook, handle = model()
    try:
        base, opt = optimizer(net)  # Preserve Adam-before-LazyLinear-initialization order.
        history = []
        best = fit(net, hook, opt, rng, data, 1, 20, 0., history, dict(loss=float('inf')))
        bundle = dict(epoch=20, model=cpu(net.state_dict()), adam=cpu(base.state_dict()),
                      numpy_rng=copy.deepcopy(rng.bit_generator.state), numpy_global_rng=np.random.get_state(),
                                            torch_rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state_all(), history=history, best=best,
                      device=torch.cuda.get_device_name(0), cuda_devices=torch.cuda.device_count())
        torch.save(bundle, OUT / 'warmup.pt')  # Save BEFORE measurement, without selecting/reloading best.
        geometry.write_json(OUT / 'warmup_curve.json', history)
        hook.capture = True
        indices = data['itr']
        covariances = []
        for j in np.array_split(indices, int(np.ceil(len(indices) / 128))):
            predict(net, hook, data['x'][j], data['sb'][j], 0., batch=len(j))
            covariances.append(hook.latest.numpy().copy())
        cov = np.concatenate(covariances)
        hook.capture = False
        measurements = {s: geometry.measure_alpha(cov[data['sb'][indices] == i],
                        data['y'][indices][data['sb'][indices] == i], seed=42) for i, s in enumerate(SUBJECTS)}
        np.savez(OUT / 'measurements.npz', covariance=cov, indices=indices, y=data['y'][indices], sb=data['sb'][indices])
        geometry.write_json(OUT / 'measurements.json', dict(epoch=20, subjects=measurements, measured_utc=now()))
    finally:
        handle.remove()
    protocol['prepared_utc'] = now()
    audit(protocol)
    geometry.write_json(OUT / 'protocol.json', protocol)
    seal(OUT / 'prepared_manifest.json', [OUT / n for n in ('protocol.json', 'prepared.npz', 'warmup.pt',
                                                           'warmup_curve.json', 'measurements.npz', 'measurements.json')])


def train(arm):
    prepared()
    assert not (OUT / 'freeze.json').exists(), 'E evaluation frozen; no further training in this run'
    assert not (OUT / f'{arm}_selection.json').exists(), f'{arm} already selected; refusing overwrite'
    measured = read_json(OUT / 'measurements.json')['subjects']
    own = np.array([measured[s]['alpha'] for s in SUBJECTS])
    requested = geometry.arm_alphas(arm, own)
    assert requested.shape == (9,) and np.isfinite(requested).all() and ((requested >= 0) & (requested <= 1)).all()
    bundle = load(OUT / 'warmup.pt')
    net, hook, handle = model()
    try:
        net.load_state_dict(bundle['model'], strict=True)
        base, opt = optimizer(net)
        base.load_state_dict(bundle['adam'])
        assert torch.cuda.device_count() == bundle['cuda_devices'] and torch.cuda.get_device_name(0) == bundle['device']
        rng = np.random.default_rng()
        rng.bit_generator.state = bundle['numpy_rng']
        np.random.set_state(bundle['numpy_global_rng'])
        torch.set_rng_state(bundle['torch_rng']); torch.cuda.set_rng_state_all(bundle['cuda_rng'])
        alpha = torch.tensor(requested, dtype=torch.float32, device='cuda') if arm in ('own', 'donor') else float(requested[0])
        with np.load(OUT / 'prepared.npz') as data:
            history = copy.deepcopy(bundle['history'])
            best = fit(net, hook, opt, rng, data, 21, 100, alpha, history, cpu(bundle['best']))
            effective = np.zeros(9) if best['epoch'] <= 20 else requested
            torch.save(best['state'], OUT / f'{arm}.pt')  # Bare original state_dict, no hook keys.
            iva = data['iva']
            np.savez(OUT / f'{arm}_valprobs.npz', p=best['probs'], indices=iva, y=data['y'][iva], sb=data['sb'][iva])
        geometry.write_json(OUT / f'{arm}_curve.json', history)
        geometry.write_json(OUT / f'{arm}_selection.json', dict(arm=arm, selected_utc=now(), best_epoch=best['epoch'],
            val_ce=best['loss'], requested_alpha=requested.tolist(), effective_alpha=effective.tolist(),
            model_type='personalized_shared' if arm in ('own', 'donor') else 'identity_agnostic_shared',
            trained_through_epoch=100, continuation_epochs=80))
        seal(OUT / f'{arm}_manifest.json', [OUT / 'prepared_manifest.json', *arm_files(arm)])
    finally:
        handle.remove()


def arm_files(arm):
    return [OUT / f'{arm}{suffix}' for suffix in ('.pt', '_curve.json', '_selection.json', '_valprobs.npz')]


def summary(p, y, sb):
    ok = p.argmax(1) == y
    per = [float(ok[sb == i].mean()) for i in range(9)]
    return dict(pooled=float(ok.mean()), kappa=float((ok.mean() - .25) / .75),
                low4=float(np.mean(np.array(per)[[1, 3, 4, 5]])),
                high5=float(np.mean(np.array(per)[[0, 2, 6, 7, 8]])), per_subject=dict(zip(SUBJECTS, per)))


def evaluate():
    protocol = prepared()
    selections, paths = {}, [OUT / 'prepared_manifest.json', *RAW, *REFERENCES.values()]
    paths.extend(Path(p) if Path(p).is_absolute() else ROOT / p
                 for p in read_json(OUT / 'prepared_manifest.json')['inputs'])
    for arm in ARMS:
        audit(read_json(OUT / f'{arm}_manifest.json'))
        selections[arm] = read_json(OUT / f'{arm}_selection.json')
        assert selections[arm]['trained_through_epoch'] == 100
        paths.extend([OUT / f'{arm}_manifest.json', *arm_files(arm)])
    freeze_path = OUT / 'freeze.json'
    if not freeze_path.exists():
        geometry.write_json(freeze_path, dict(frozen_utc=now(), selection=selections,
            sources=geometry.source_hashes(SOURCES), inputs=geometry.source_hashes(paths)))
    freeze = read_json(freeze_path)
    audit(freeze)
    probabilities, replay = {}, {}
    with np.load(OUT / 'prepared.npz') as data:
        for arm in ARMS:
            net, hook, handle = model()
            try:
                net.load_state_dict(load(OUT / f'{arm}.pt'), strict=True)
                values = np.array(selections[arm]['effective_alpha'], dtype=np.float32)
                alpha = torch.tensor(values, device='cuda') if arm in ('own', 'donor') else float(values[0])
                iva = data['iva']
                actual = predict(net, hook, data['x'][iva], data['sb'][iva], alpha, batch=len(iva))
                with np.load(OUT / f'{arm}_valprobs.npz') as saved:
                    for key, expected in (('indices', iva), ('y', data['y'][iva]), ('sb', data['sb'][iva])):
                        np.testing.assert_array_equal(saved[key], expected)
                    np.testing.assert_allclose(actual, saved['p'], atol=TOL, rtol=TOL)
                    replay[arm] = float(np.max(np.abs(actual - saved['p'])))
                probabilities[arm] = predict(net, hook, data['xe'], data['sb'], alpha)
            finally:
                handle.remove()
        sb = data['sb'].copy()
    geometry.write_json(OUT / 'validation_replay.json', dict(completed_utc=now(), max_abs_error=replay, tolerance=TOL))
    audit(freeze)
    opened = now()  # The only E-label decoding gate, after every arm passed validation replay.
    y = np.concatenate([io.loadmat(DATA / f'BCIC_S{s:02d}_E.mat', variable_names=['y_test'])['y_test']
                        .reshape(-1).astype(np.int64) for s in range(1, 10)])
    for labels in y.reshape(9, 288):
        np.testing.assert_array_equal(np.bincount(labels, minlength=4), [72] * 4)
    for name, path in REFERENCES.items():
        with np.load(path) as ref:
            pkey, ykey, skey = ('p_deep', 'yte', 'sb') if name.endswith('pred42') else ('probability', 'labels', 'subject')
            np.testing.assert_array_equal(ref[ykey], y)
            np.testing.assert_array_equal(ref[skey], sb)
            probabilities[name] = ref[pkey].copy()  # Reuse existing predictions, never build a new ensemble.
    scores = {a: summary(p, y, sb) for a, p in probabilities.items()}
    signs = np.array(list(itertools.product((-1., 1.), repeat=9)))
    comparisons = {}
    for arm, p in probabilities.items():
        assert p.shape == (2592, 4) and np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(1), 1., atol=2e-6)
        np.savez(OUT / f'{arm}_testprobs.npz', p=p, y=y, sb=sb)
        if arm not in ARMS:
            continue
        for control in ('original', 'fixed_half', 'donor'):
            if arm == control:
                continue
            delta = np.array(list(scores[arm]['per_subject'].values())) - np.array(list(scores[control]['per_subject'].values()))
            comparisons[f'{arm}_vs_{control}'] = dict(delta_pp=float(100 * delta.mean()), subject_delta_pp=(100 * delta).tolist(),
                signflip_512_p=float((np.abs(signs @ delta / 9) >= abs(delta.mean()) - 1e-12).mean()))
    audit(freeze)
    geometry.write_json(OUT / 'results.json', dict(completed_utc=now(), E_labels_opened_utc=opened,
        freeze_utc=freeze['frozen_utc'], selection=selections, scores=scores, comparisons=comparisons,
        historical_reference=protocol['historical_reference'], interpretation=protocol['boundaries']))
    print(json.dumps(scores, ensure_ascii=False, indent=2), flush=True)


def check():
    existing = [p for p in SOURCES if p.exists()]
    for path in existing:
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    idx = np.random.default_rng(42).permutation(2592)
    assert len(set(idx[:388]) & set(idx[388:])) == 0
    result = dict(checked_utc=now(), cpu_structure_only=True, gpu_selftest='deferred to main agent',
                  syntax_ok=[str(p.relative_to(ROOT)) for p in existing],
                  missing_sources=[str(p) for p in SOURCES if not p.exists()],
                  missing_inputs=[str(p) for p in [*RAW, *REFERENCES.values()] if not p.exists()],
                  split=dict(train=len(idx[388:]), validation=len(idx[:388])))
    if (OUT / 'protocol.json').exists():
        prepared()
        for path in OUT.glob('*_manifest.json'):
            audit(read_json(path))
        if (OUT / 'freeze.json').exists():
            audit(read_json(OUT / 'freeze.json'))
        result['saved_manifests_valid'] = True
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('prepare', 'train', 'evaluate', 'check'))
    parser.add_argument('--seed', required=True, type=int, choices=(42,))
    parser.add_argument('--arm', choices=ARMS, help='train one arm; omit to train all five')
    args = parser.parse_args()
    if args.arm and args.stage != 'train':
        parser.error('--arm applies only to train; evaluate always freezes and evaluates all five arms')
    global geometry
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f'{OUT.name}.log').open('a', encoding='utf-8', buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print(f'\n{now()} stage={args.stage} seed=42 arm={args.arm or "all"}', flush=True)
            try:
                if args.stage != 'check' or (OUT / 'protocol.json').exists():
                    from analysis import covcorr_geometry as geometry
                    assert tuple(geometry.ARMS) == ARMS
                if args.stage == 'train':
                    for arm in ([args.arm] if args.arm else ARMS):
                        train(arm)
                else:
                    {'prepare': prepare, 'evaluate': evaluate, 'check': check}[args.stage]()
            except Exception:
                import traceback
                traceback.print_exc()
                raise SystemExit(1)


if __name__ == '__main__':
    main()
