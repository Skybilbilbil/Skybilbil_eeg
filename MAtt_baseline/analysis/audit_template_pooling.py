"""Direction/length controls and trial reuse audit for calibration_budget, post hoc."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from exp_calibration_budget import (ROOT, REF, OUT as ORIG, iv_data, mi_data, coordinates,
                                    metrics, source_hash, read)
from finalize_measurement_decoder import EXTERNAL_SUBJECTS, external_record, estimate_person

OUT = ORIG.parent / "template_pooling"


def iiia():
    data = ROOT/"saved_data/bcic3a"
    manifest = read(REF/"IIIa_prediction_manifest.json")
    train, test = [], []
    for s in EXTERNAL_SUBJECTS:
        path = data/(s+".gdf")
        assert source_hash(path)==manifest["gdf_sha256"][s]
        x,y,future,clean = external_record(path)
        path = data/"labels"/(s+".txt")
        assert source_hash(path)==read(REF/"IIIa_results.json")["label_sha256"][s]
        labels = np.loadtxt(path,dtype=int).ravel()-1
        np.testing.assert_array_equal(labels[~future],y[~future])
        for cohort,use in ((train,clean & ~future),(test,clean & future)):
            cohort.append((x[use],labels[use],None))
    return train,test


def control(train,y,held):
    # Independent expression for inverse residual covariance: Woodbury on trials.
    b,d,v = map(np.stack,zip(*(estimate_person(x,t) for x,t in zip(train,y))))
    g = d.mean(0)
    noise = np.mean([3*np.mean(u)/(4*np.bincount(t)[0]) for u,t in zip(v,y)])
    a = np.clip(1-noise*(len(y)-1)*4*d.shape[-1]/np.sum((d-g)**2),0,1)
    residual = np.vstack([(x-m-p[t])/np.sqrt(u) for x,t,m,p,u in zip(train,y,b,d,v)])
    n = len(residual)
    cf = cho_factor(residual@residual.T+n*np.eye(n))
    def metric(x):
        return 2*(x-cho_solve(cf,residual@x.T).T@residual)
    # Equalize each of the four radii in the actual metric, keeping own angles.
    arms = {}
    for i,x in enumerate(held):
        own = d[i]/np.sqrt(v[i])
        group = g/np.sqrt(v[i])
        mixed = a*own+(1-a)*group
        def length(u):
            return np.sqrt((u*metric(u)).sum(1,keepdims=True))
        centers = dict(own=own,group=group,estimated=mixed,quarter=.25*own+.75*group,
                       length_only=own*length(mixed)/length(own),
                       angle_only=mixed*length(own)/length(mixed))
        for k,p in centers.items():
            # Expand squared distance; common trial term cancels.
            z = (x-b[i])/np.sqrt(v[i])
            wt = metric(p)
            score = 2*z@wt.T-(p*wt).sum(1)
            arms.setdefault(k,[]).append(score.argmax(1))
    return {k:np.concatenate(x) for k,x in arms.items()}, a


def audit(name, days, fs, seed):
    t,e = days
    tr,te = [[coordinates(row[0],list(range(row[0].shape[1])),fs) for row in day] for day in (t,e)]
    y = [r[1] for r in t]
    labels = np.concatenate([r[1] for r in e])
    people = np.repeat(np.arange(len(e)),[len(r[1]) for r in e])
    rng = np.random.default_rng(seed)
    report = {}
    output = dict(labels=labels,people=people)
    if name=="IIIa":
        sizes = np.array([np.bincount(a) for a in y])
        print("IIIa training counts",sizes,flush=True)
        draws = np.array([[[rng.permutation(np.where(a==c)[0])[:8] for c in range(4)]
                           for a in y] for _ in range(32)])
    else:
        ref = np.load(ORIG/f"{name}_full.npz")
        np.testing.assert_array_equal(labels,ref["labels"])
        np.testing.assert_array_equal(people,ref["subject"])
    for m in (4,8):
        if name=="IIIa":
            ids = draws[:,:,:,:m]
        else:
            saved = np.load(ORIG/f"{name}_{m}.npz")
            ids = saved["indices"]
        output[f"indices_{m}"] = ids
        predictions = []
        alpha = []
        for subset in ids:
            assert all(len(np.unique(ix))==4*m for ix in subset)
            train = [x[ix.ravel()] for x,ix in zip(tr,subset)]
            tags = [a[ix.ravel()] for a,ix in zip(y,subset)]
            assert all(np.all(np.bincount(a)==m) for a in tags)
            p,w = control(train,tags,te)
            predictions.append(p)
            alpha.append(w)
        pred = {k:np.stack([s[k] for s in predictions]) for k in p}
        if name!="IIIa":
            np.testing.assert_allclose(alpha,saved["weights"],atol=1e-10)
            for k in ("own","estimated","group"):
                np.testing.assert_array_equal(saved[k],pred[k])
        summary = {k:metrics(labels,people,z,seed,pred["estimated"]) for k,z in pred.items()}
        print(name,m,round(np.mean(alpha),3),{k:float(round(v["mean"]*100,2)) for k,v in summary.items()},flush=True)
        report[m] = dict(scores=summary,weights=alpha)
        output.update({f"{k}_{m}":z for k,z in pred.items()})
    with (OUT/f"{name}.npz").open("xb") as fp:
        np.savez_compressed(fp,**output)
    with (OUT/f"{name}.json").open("x") as fp:
        json.dump(report,fp,indent=2,allow_nan=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True,choices=[42])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    print("post hoc, same sampled training rows, fixed second-day or IIIa clean test rows",
          args.seed,source_hash(Path(__file__)),source_hash(ORIG/"config.json"),flush=True)
    with threadpool_limits(limits=1):
        audit("IIIa",iiia(),250,args.seed)
        audit("MI4",mi_data(),256,args.seed)
        audit("IV",iv_data(ROOT.parent/"EEG_Data/BCI_IIa/BCICIV_2a_gdf.zip",
              REF.parent/"erd_same_session_fit/true_labels.zip"),250,args.seed)
