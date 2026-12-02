"""重建并保存 seed42 双深度成员+经典分支；同一 bundle 可独立重载验证。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from torch.nn.functional import cross_entropy

from audit_common_personal_closure import RES, predictions_metrics
from exp_mixopt_d12 import ARGS, DATA, ROOT, STEP, WIN, MixOptimizer, bp, build_matt_model, cov_tn, load_split, logvec

OUT = RES / 'reproducible_shared_fusion'
DIMS = (12, 18)


def model_for(dim, device):
    return build_matt_model(WIN, STEP, dict(ARGS, d_attn_out=dim)).to(device)


@torch.inference_mode()
def predict_deep(model, x, device):
    return torch.cat([model(b.to(device).unsqueeze(1)).cpu() for b in x.split(128)]).softmax(1).numpy().astype(float)


def classic_features(x):
    return logvec(cov_tn(bp(np.asarray(x, dtype=np.float32))[:, :, 124:562]))


def predict_fusion(bundle, aligned_batch, device):
    """输入 (n,22,562) 已按研究条件完成 EA 的批次，输出四类概率。"""
    x = torch.as_tensor(aligned_batch, dtype=torch.float32)
    assert x.ndim == 3 and tuple(x.shape[1:]) == (22, 562)
    deep = []
    for dim in DIMS:
        model = model_for(dim, device).eval()
        model.load_state_dict(bundle['deep'][dim])
        deep.append(predict_deep(model, x, device))
    feature = (classic_features(aligned_batch) - bundle['mean'].numpy()) / bundle['scale'].numpy()
    p_classic = softmax(feature @ bundle['coef'].numpy().T + bundle['intercept'].numpy(), axis=1)
    p_deep = np.mean(deep, axis=0)
    w = bundle['weight']
    return {'classic': p_classic, 'deep': p_deep, 'fusion': (1-w)*p_classic+w*p_deep}


def train_t(seed, x, y, device):
    order = np.random.default_rng(seed).permutation(len(x))
    va, tr = order[:388], order[388:]
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    xv, yv = xt[va].to(device).unsqueeze(1), yt[va].to(device)
    selection, states, pva = {}, {}, []
    for dim in DIMS:
        rng = np.random.default_rng(seed)
        np.testing.assert_array_equal(order, rng.permutation(len(x)))
        torch.manual_seed(seed)
        model = model_for(dim, device)
        opt = MixOptimizer(torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=.02))
        best = float('inf')
        assert len(tr) == 2204
        for epoch in range(1, 101):
            model.train()
            perm = rng.permutation(tr)
            for i in range(0, len(perm)-127, 128):
                ids = perm[i:i+128]
                loss = cross_entropy(model(xt[ids].to(device).unsqueeze(1)), yt[ids].to(device))
                opt.zero_grad(); loss.backward(); opt.step()
            if epoch % 5 == 0:
                with torch.inference_mode():
                    val_loss = float(cross_entropy(model.eval()(xv), yv))
                if val_loss < best:
                    best = val_loss
                    states[dim] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    selection[dim] = {'epoch': epoch, 'validation_nll': best}
        model.load_state_dict(states[dim])
        pva.append(predict_deep(model.eval(), xt[va], device))
        print('T selected depth', dim, selection[dim], flush=True)
    f = classic_features(x)
    mean, scale = f[tr].mean(0), f[tr].std(0) + 1e-6
    classic = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit((f[tr]-mean)/scale, y[tr])
    np.testing.assert_array_equal(classic.classes_, np.arange(4))
    pc, pd = classic.predict_proba((f[va]-mean)/scale), np.mean(pva, axis=0)
    curve = {f'{w:.2f}': int((((1-w)*pc+w*pd).argmax(1) == y[va]).sum())
             for w in np.linspace(0, 1, 21).round(2)}
    w = float(max(curve, key=curve.get))
    tensors = {k: torch.from_numpy(v.copy()) for k,v in
               [('mean',mean), ('scale',scale), ('coef',classic.coef_), ('intercept',classic.intercept_)]}
    return {'seed': seed, 'weight': w, 'deep': states, **tensors}, {'deep': selection, 'T_validation_curve': curve,
                                                                   'T_validation_count': len(va), 'T_training_count': len(tr)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=[42], required=True)
    parser.add_argument('--stage', choices=['train','verify'], required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.stage == 'train' and device != 'cuda':
        raise RuntimeError('请在可用 GPU 上训练两支模型；verify 支持 CPU。')
    path = OUT / 'shared_bundle_s42.pt'
    sources = [Path(__file__), Path(__file__).with_name('exp_mixopt_d12.py'), ROOT / 'preprocess/alignment.py',
               ROOT/'MAtt_baseline/utils/functions.py', *sorted((ROOT/'MAtt_baseline/mAtt').glob('*.py')),
               *sorted(DATA.glob('BCIC_S0[1-9]_[TE].mat'))]
    hash_inputs = lambda: {str(p.resolve().relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    per = load_split()  # EA按既定研究配置使用未标注T+E；任何T选择都不使用E标签。
    if args.stage == 'train':
        assert not path.exists(), '已存在 bundle，不覆盖'
        hashes = hash_inputs()
        bundle, selection = train_t(args.seed, np.concatenate([a[0] for a in per]).astype(np.float32),
                                  np.concatenate([a[1] for a in per]), device)
        OUT.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as f:
            torch.save(bundle, f)
        selection.update({'weight':bundle['weight'], 'source_sha256':hashes, 'torch':torch.__version__,
                          'selected_before_E_evaluation':True, 'scope':'new run of the same narrow seed42 recipe; not replacement for the historical probabilities'})
        with (OUT/'T_selection.json').open('x', encoding='utf-8') as f:
            json.dump(selection, f, indent=2)
    else:
        selection = json.loads((OUT/'T_selection.json').read_text())
    assert hash_inputs() == selection['source_sha256']
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    assert bundle['seed'] == args.seed and bundle['weight'] == selection['weight']
    for split, xi, yi in (('E', 2, 3),):
        x, y = np.concatenate([a[xi] for a in per]), np.concatenate([a[yi] for a in per])
        p = predict_fusion(bundle, x, device)
        metrics = predictions_metrics(p, y)
        if args.stage == 'train':
            np.savez_compressed(OUT/'E_predictions.npz', labels=y, **p)
            with (OUT/'results.json').open('x', encoding='utf-8') as f:
                json.dump({'bundle_sha256':hashlib.sha256(path.read_bytes()).hexdigest(), 'E':metrics}, f, indent=2)
        else:
            saved = json.loads((OUT/'results.json').read_text())
            assert saved['bundle_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(OUT/'E_predictions.npz') as cache:
                np.testing.assert_array_equal(cache['labels'],y)
                for k in p:
                    np.testing.assert_allclose(p[k], cache[k], rtol=1e-4, atol=1e-5)
                    np.testing.assert_array_equal(p[k].argmax(1), cache[k].argmax(1))
            assert metrics == saved['E']
        print(split, {k:round(100*v['accuracy'],4) for k,v in metrics.items()}, 'weight', bundle['weight'])


if __name__ == '__main__':
    main()
