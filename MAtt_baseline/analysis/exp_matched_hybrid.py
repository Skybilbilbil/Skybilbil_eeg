"""On one IV-2a split, distinguish shared, calibrated and separately trained personal branches."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from exp_matched_adaptation import (BAND, GRID, OLD, OUT as CAL, STAGE, blend, key, labels, loss,
                                    read, score, source_hash, write)

IND = STAGE.parent/"matched_individual"
OUT = STAGE.parent/"matched_hybrid"


def predictions(day,params):
    c,individual,b,s = [np.load(d/f"{day}.npz") for d in (CAL,IND,BAND,STAGE)]
    rows = c["index"]
    for a in (individual,b,s):
        np.testing.assert_array_equal(a["index"],rows)
    people = rows//288
    person = individual["individual"]
    person = person/person.sum(axis=1,keepdims=True)
    base = c["shared"]
    p = dict(shared=base,stage=c["shared_own_stage"],mix=c["shared_own_mix"],
             calibrated=c["personal"],individual=person)
    alpha = np.array(read(CAL/"selection.json")["shared_calibration"]["bank"])
    assert read(CAL/"selection.json")["personal"]=="shared_own_bank"
    for source in ("own","others","donor"):
        template = sum(alpha[j+2]*np.log(b[f"{source}_{j}"].clip(1e-12)) for j in range(7))
        direction = alpha[1]*s["e2r_"+("other8" if source=="others" else source)]
        shared = alpha[0]*np.log(base.clip(1e-12))
        p["both_"+source] = softmax(shared+direction+template,axis=1)
        p["drop_windows_"+source] = softmax(shared+template,axis=1)
        p["drop_bands_"+source] = softmax(shared+direction,axis=1)
    np.testing.assert_allclose(p["both_own"],p["calibrated"],atol=1e-10)
    if day=="T":
        y = np.load(OLD/"T_validation.npz")["labels"]
        q = p["calibrated"]
        nll = [loss(y,blend(q,person,w)) for w in GRID]
        params["weight"] = GRID[np.argmin(nll)]
        params["T_curve"] = nll
        params["accuracy_weight"] = min(GRID,key=lambda w:key(y,blend(q,person,w)))
        params["unadjusted_weight"] = min(GRID,key=lambda w:loss(y,blend(base,person,w)))
        # Shrink the individual validation loss curve towards one cohort-average curve.
        params["individual_weights"] = []
        for i in range(9):
            use = people==i
            curve = [loss(y[use],blend(q[use],person[use],w)) for w in GRID]
            params["individual_weights"].append(GRID[np.argmin(np.add(nll,curve))])
    w = params["weight"]
    p["hybrid"] = blend(p["calibrated"],person,w)
    p["accuracy"] = blend(p["calibrated"],person,params["accuracy_weight"])
    p["adaptive"] = blend(p["calibrated"],person,np.array(params["individual_weights"])[people,None])
    p["simple"] = blend(base,person,params["unadjusted_weight"])
    for arm in ("shared","both_others","both_donor","drop_windows_own","drop_bands_own"):
        p["hybrid_"+arm] = blend(p[arm],person,w)
    with (OUT/f"{day}.npz").open("xb") as fp:
        np.savez_compressed(fp,index=rows,**p)
    return p,people


def main(seed):
    OUT.mkdir(exist_ok=True)
    for k,digest in read(CAL/"frozen.json").items():
        assert source_hash(CAL/k)==digest
    assert read(IND/"selection.json")["split"]==source_hash(OLD/"T_validation.npz")
    params = dict(seed=seed,script=source_hash(Path(__file__)),scope="historical development",
                  sources={d.name:{k:source_hash(d/k) for k in ("T.npz","E.npz","selection.json")}
                           for d in (CAL,IND,BAND,STAGE)})
    t,pt = predictions("T",params)
    write(OUT/"selection.json",params)
    print("T NLL / accuracy / individual",params["weight"],params["accuracy_weight"],
          params["individual_weights"],flush=True)
    e,pe = predictions("E",read(OUT/"selection.json"))
    write(OUT/"frozen.json",{k:source_hash(OUT/k) for k in ("T.npz","E.npz","selection.json")})
    results = {}
    for day,p,people,y in (("T",t,pt,np.load(OLD/"T_validation.npz")["labels"]),("E",e,pe,labels("E"))):
        results[day] = {}
        for name,prob in p.items():
            m = score(y,people,p["shared"],prob,seed)
            results[day][name] = m
            print(day,name,m["counts"],round(m["acc"]*100,2),round(m["nll"],4),m["net"])
        for name in ("calibrated","hybrid","adaptive","accuracy"):
            for k,base in p.items():
                results[day][name+"_vs_"+k] = score(y,people,base,p[name],seed)
    write(OUT/"results.json",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True,choices=[42])
    main(parser.parse_args().seed)
