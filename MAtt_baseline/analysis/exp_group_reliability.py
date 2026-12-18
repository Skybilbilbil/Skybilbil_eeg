"""Follow-up after observing the small IIIa cohort: estimate group noise too."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from audit_template_pooling import OUT as CHECK, iiia
from exp_calibration_budget import (ROOT, REF, OUT as ORIG, coordinates, iv_data,
                                    mi_data, metrics, source_hash)
from finalize_measurement_decoder import estimate_person

OUT = ORIG.parent / "group_reliability"


def predict(train,y,held):
    b,d,v = map(np.stack,zip(*(estimate_person(x,t) for x,t in zip(train,y))))
    g = d.mean(0)
    s = len(y)
    noise = np.mean([3/16*np.sum(1/np.bincount(t))*u.mean() for u,t in zip(v,y)])
    deviation = max(0,1-(1-1/s)*noise/np.square(d-g).mean())
    common = max(0,1-noise/s/np.square(g).mean())
    # Normalize so total template amplitude stays on the original scale.
    w = min(1,deviation/common) if common>0 else 1.
    pools = {"own":d, "group":np.broadcast_to(g,d.shape), "quarter":.25*d+.75*g,
             "half":.5*(d+g), "deviation":g+deviation*(d-g), "relative":g+w*(d-g),
             "wrong":g+w*(np.roll(d,-1,axis=0)-g)}
    u = np.vstack([(x-m-p[t])/np.sqrt(q) for x,t,m,p,q in zip(train,y,b,d,v)])
    n = len(u)
    if n < u.shape[1]:
        chol = cho_factor(u@u.T+n*np.eye(n))
        def metric(z):
            return 2*(z-cho_solve(chol,u@z.T).T@u)
    else:
        chol = cho_factor(.5*(np.eye(u.shape[1])+u.T@u/n))
        def metric(z):
            return cho_solve(chol,z.T).T
    pred = []
    for i,x in enumerate(held):
        z = (x-b[i])/np.sqrt(v[i])
        p = np.vstack([q[i] for q in pools.values()])/np.sqrt(v[i])
        wt = metric(p)
        score = 2*z@wt.T-(p*wt).sum(1)
        pred.append(score.reshape(len(x),len(pools),4).argmax(2))
    return dict(zip(pools,np.vstack(pred).T)), [deviation,common,w]


def audit(name, days, fs, seed):
    t,e = days
    tr,te = [[coordinates(row[0],list(range(row[0].shape[1])),fs) for row in day] for day in (t,e)]
    y = [r[1] for r in t]
    labels = np.concatenate([r[1] for r in e])
    people = np.repeat(np.arange(len(e)),[len(r[1]) for r in e])
    rng = np.random.default_rng(seed)
    report = {}
    output = dict(labels=labels,people=people)
    pool = np.load(CHECK/f"{name}.npz")
    np.testing.assert_array_equal(pool["labels"],labels)
    if name=="IIIa":
        draws = np.array([[[rng.permutation(np.where(a==c)[0])[:20] for c in range(4)]
                           for a in y] for _ in range(32)])
    for m in [4,8,12,16,20]+([40] if name=="IV" else []):
        if name=="IIIa":
            ids = draws[:,:,:,:m]
        else:
            prev = np.load(ORIG/f"{name}_{m}.npz")
            ids = prev["indices"]
        if m<=8:
            np.testing.assert_array_equal(ids,pool[f"indices_{m}"])
        output[f"indices_{m}"] = ids
        repetitions, coefficients = [], []
        for subset in ids:
            train = [x[ix.ravel()] for x,ix in zip(tr,subset)]
            tags = [a[ix.ravel()] for a,ix in zip(y,subset)]
            assert all(np.all(np.bincount(a)==m) for a in tags)
            p,w = predict(train,tags,te)
            repetitions.append(p)
            coefficients.append(w)
        pred = {k:np.stack([s[k] for s in repetitions]).astype(np.int8) for k in p}
        if name!="IIIa":
            for k in ("own","group","half","estimated"):
                np.testing.assert_array_equal(prev[k],pred[k if k!="estimated" else "deviation"])
        if m<=8:
            np.testing.assert_array_equal(pred["quarter"],pool[f"quarter_{m}"])
        summary = {k:metrics(labels,people,z,seed,pred["relative"]) for k,z in pred.items()}
        print(name,m,np.round(np.mean(coefficients,0),3),{k:float(round(a["mean"]*100,2))
                                                         for k,a in summary.items()},flush=True)
        report[m] = dict(scores=summary,weights=coefficients)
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
    print("post hoc after template_pooling",args.seed,source_hash(Path(__file__)),
          source_hash(ORIG/"config.json"),source_hash(Path(__file__).with_name("audit_template_pooling.py")),flush=True)
    with threadpool_limits(limits=1):
        audit("IIIa",iiia(),250,args.seed)
        audit("MI4",mi_data(),256,args.seed)
        audit("IV",iv_data(ROOT.parent/"EEG_Data/BCI_IIa/BCICIV_2a_gdf.zip",
              REF.parent/"erd_same_session_fit/true_labels.zip"),250,args.seed)
