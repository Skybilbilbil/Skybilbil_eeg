"""A single pooled kernel classifier and personal covariance directions on the same trials."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.linalg import solve
from scipy.optimize import minimize_scalar
from scipy.signal import butter, sosfiltfilt
from scipy.special import softmax

from exp_direct_stage_fusion import DATA, OLD, STAGE, SUBJECTS, labels, loss, read, source_hash
from finalize_measurement_decoder import predict

OUT = STAGE.parent / "band_readout"
BANDS = [(8,30),(8,13),(13,30),(4,8),(13,20),(20,30),(30,40)]
VIEWS = dict(broad=[0], rhythm=[0,1,2], bank=[0,1,2,3,4,5,6])
SOURCES = ("own","others","donor")


def signals(day):
    key = "x_train" if day=="T" else "x_test"
    hashes = read(STAGE/"selection.json")["inputs"]
    signals = []
    for person in SUBJECTS:
        path = DATA/f"BCIC_{person}_{day}.mat"
        assert source_hash(path)==hashes[path.name]
        signals.append(loadmat(path,variable_names=[key])[key][:,:,124:562].astype(float))
    return signals


def features(blocks,band):
    sos = butter(4,band,btype="bandpass",fs=128,output="sos")
    data = []
    for x in blocks:
        filt = sosfiltfilt(sos,x,axis=-1)
        z = np.stack(np.split(filt,2,axis=-1),axis=1)
        z -= z.mean(-1,keepdims=True)
        cov = z @ z.swapaxes(-1,-2)
        # One whole interval and two ordered windows, same trace and ridge as v41.
        full = filt - filt.mean(-1,keepdims=True)
        c = np.concatenate([(full@full.swapaxes(-1,-2))[:,None],cov],axis=1)
        c = .95*c/np.trace(c,axis1=-2,axis2=-1)[...,None,None]+.05*np.eye(22)/22
        w,u = np.linalg.eigh(c)
        log = (u*np.log(w)[...,None,:]) @ u.swapaxes(-1,-2)
        a,b = np.triu_indices(22)
        data.append(log[...,a,b]*np.where(a==b,1.,np.sqrt(2)))
    return np.concatenate(data)


def scale(score, y):
    res = minimize_scalar(lambda a: loss(y,softmax(np.exp(a)*score,axis=1)),
                          bounds=(-7,5),method="bounded")
    assert res.success
    return float(np.exp(res.x))


def sqdist(x,z):
    return ((x*x).sum(1)[:,None]+(z*z).sum(1)-2*x@z.T).clip(0)


def shared_fit(x,train,val,y):
    # Gaussian kernel ridge, one fixed coefficient matrix, no person lookup at inference.
    xt = x[train]
    d2 = sqdist(xt,xt)
    v2 = sqdist(x[val],xt)
    median = np.median(d2[np.triu_indices(len(xt),1)])
    target = np.eye(4)[y[train]]-.25
    trials = []
    best = np.inf
    for g in (.3,1.,3.):
        k = np.exp(-g*d2/median)
        kv = np.exp(-g*v2/median)
        for reg in (.01,.1,1.):
            a = solve(k+reg*np.eye(len(k)),target,assume_a="pos")
            z = kv@a
            s = scale(z,y[val])
            p = softmax(s*z,axis=1)
            nll = loss(y[val],p)
            trials.append(dict(g=g,reg=reg,s=s,nll=nll,correct=int((p.argmax(1)==y[val]).sum())))
            if nll < best:
                best = nll
                fitted = dict(median=median,choice=trials[-1]),a,p
    fitted[0]["grid"] = trials
    return fitted


def main(seed):
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"selection.json").exists()
    split = np.load(OLD/"T_validation.npz")
    tr,va = split["train"],split["validation"]
    np.testing.assert_array_equal(np.r_[va,tr],np.random.default_rng(seed).permutation(2592))
    groups = [tr[tr//288==i] for i in range(9)]
    y = labels("T")
    yt = [y[g] for g in groups]
    selection = dict(seed=seed, bands=BANDS, views=VIEWS, stage=source_hash(STAGE/"selection.json"),
                     script=source_hash(Path(__file__)),shared={},personal={},
                     scope="IV-2a development, T validation NLL only, E predictions without labels")
    raw = signals("T")
    t = [features(raw,b) for b in BANDS]
    models = {}
    for day in ("T","E"):
        held = t if day=="T" else [features(signals_e,b) for b in BANDS]
        rows = va if day=="T" else np.arange(2592)
        preds = {}
        for view,bands in VIEWS.items():
            # Match window-based direct prediction, and test the extra whole interval.
            for key,sl in (("whole",slice(0,1)),("two",slice(1,3))):
                name = view+"_"+key
                get = lambda parts: np.concatenate([parts[j][:,sl].reshape(2592,-1) for j in bands],axis=1)
                x = get(t)
                if day=="T":
                    params,a,p = shared_fit(x,tr,va,y)
                    selection["shared"][name] = params
                    models[name] = a
                else:
                    params = selection["shared"][name]
                    cfg = params["choice"]
                    k = np.exp(-cfg["g"]*sqdist(get(held),x[tr])/params["median"])
                    p = softmax(cfg["s"]*(k@models[name]),axis=1)
                preds["kernel_"+name] = p
                if day=="T":
                    print(name,params["choice"],flush=True)
        # Fit each band separately to avoid estimating thousands of cross-band covariances.
        for i in range(len(BANDS)):
            x = t[i][:,1:].reshape(2592,-1)
            h = held[i][:,1:].reshape(9,288,-1)
            d = predict([x[g] for g in groups],yt,h,"shrink_half")
            for arm in SOURCES:
                z = -.5*x.shape[1]*np.concatenate(d[arm])[rows]
                if day=="T" and arm=="own":
                    selection["personal"][str(i)] = scale(z,y[va])
                preds[f"{arm}_{i}"] = softmax(selection["personal"][str(i)]*z,axis=1)
        with (OUT/f"{day}.npz").open("xb") as fp:
            np.savez_compressed(fp,index=rows,**preds)
        if day=="T":
            with (OUT/"selection.json").open("x") as fp:
                json.dump(selection,fp,allow_nan=False,indent=2)
            with (OUT/"coefficients.npz").open("xb") as fp:
                np.savez_compressed(fp,**models)
            signals_e = signals("E")
        print(day,source_hash(OUT/f"{day}.npz"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",required=True,type=int,choices=[42])
    main(parser.parse_args().seed)
