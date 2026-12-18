"""Keep the full cohort's metric; only vary which people form the template reference."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from exp_group_reliability import OUT as ORIGINAL
from audit_template_pooling import iiia
from exp_calibration_budget import ROOT, REF, coordinates, iv_data, mi_data, source_hash
from finalize_measurement_decoder import estimate_person

OUT = ORIGINAL.parent/"reference_size"


def audit(name, days, fs):
    train, test = days
    old = np.load(ORIGINAL/f"{name}.npz")
    ids = old["indices_4"]
    tr,te = [[coordinates(row[0],list(range(row[0].shape[1])),fs) for row in day] for day in (train,test)]
    subjects = len(train)
    # A target is paired with every pair of other participants. No subject is excluded from evaluation.
    triples = np.array(list(combinations(range(subjects),3)))
    summary = {}
    archive = dict(triples=triples)
    for group_size in sorted(set([3,subjects])):
        groups = triples if group_size==3 else np.arange(subjects)[None]
        weights = []
        scores = []
        for rep,ix in enumerate(ids):
            x = [a[i.ravel()] for a,i in zip(tr,ix)]
            y = [r[1][i.ravel()] for r,i in zip(train,ix)]
            b,d,v = map(np.stack,zip(*(estimate_person(a,t) for a,t in zip(x,y))))
            u = np.vstack([(a-m-p[t])/np.sqrt(q) for a,t,m,p,q in zip(x,y,b,d,v)])
            n = len(u)
            cf = cho_factor(u@u.T + n*np.eye(n))
            common = d[groups].mean(1)
            noise = 3/16 * v.mean(1)[groups].mean(1)
            rp = np.maximum(0,1-noise*(1-1/group_size)/np.square(d[groups]-common[:,None]).mean((1,2,3)))
            rg = np.maximum(0,1-noise/group_size/np.square(common).mean((1,2)))
            w = np.minimum(1,np.divide(rp,rg,out=np.ones_like(rp),where=rg>0))
            weights.append(w)
            people = []
            for i,held in enumerate(te):
                inc = (groups==i).any(1)
                # Only four linear combinations of own and group terms are needed per task.
                own = d[i]/np.sqrt(v[i])
                other = common[inc]/np.sqrt(v[i])
                g = other.reshape(-1,own.shape[1])
                def apply(a):
                    return 2*(a-cho_solve(cf,u@a.T).T@u)
                og = apply(g).reshape(other.shape)
                oo = apply(own)
                z = (held-b[i])/np.sqrt(v[i])
                personal = 2*z@oo.T
                # Use precision matrix for the group projections too.
                collective = (2*z@og.reshape(g.shape).T).reshape(len(z),-1,4)
                norm_g = (og*other).sum(-1)
                norm_o = (oo*own).sum(-1)
                cross = (og*own).sum(-1)
                a = w[inc,None]
                norm = a*a*norm_o+(1-a)**2*norm_g+2*a*(1-a)*cross
                blend = a*personal[:,None]+(1-a)*collective
                rescale = np.sqrt(norm/norm_o)
                arms = [collective-norm_g,blend-norm,
                        personal[:,None]*rescale-norm,blend/rescale-norm_o]
                pred = np.stack([s.argmax(-1) for s in arms])
                if group_size==subjects:
                    np.testing.assert_array_equal(pred[1,:,0],old["relative_4"][rep,old["people"]==i])
                match = pred==test[i][1][None,:,None]
                people.append(np.mean([match[:,test[i][1]==c].mean(1) for c in range(4)],axis=0))
            scores.append(np.stack(people))
        scores = np.stack(scores)
        archive[f"recall_{group_size}"] = scores
        archive[f"weight_{group_size}"] = np.stack(weights)
        means = scores.mean(axis=(0,3))
        summary[group_size] = dict(weight=float(np.mean(weights)),by_subject=means.tolist(),
                                  mean=dict(zip(("group","relative","length_only","angle_only"),means.mean(0))))
        print(name,group_size,np.round(np.mean(weights),3),np.round(means.mean(0)*100,3),flush=True)
    with (OUT/f"{name}.npz").open("xb") as fp:
        np.savez_compressed(fp,**archive)
    with (OUT/f"{name}.json").open("x") as fp:
        json.dump(summary,fp,indent=2,allow_nan=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True,choices=[42])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    print("post hoc, using archived seed-42 draws",args.seed,source_hash(Path(__file__)),flush=True)
    with threadpool_limits(limits=1):
        audit("IIIa",iiia(),250)
        audit("MI4",mi_data(),256)
        audit("IV",iv_data(ROOT.parent/"EEG_Data/BCI_IIa/BCICIV_2a_gdf.zip",
              REF.parent/"erd_same_session_fit/true_labels.zip"),250)
