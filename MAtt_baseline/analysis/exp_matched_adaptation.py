"""Compare fixed shared predictions before and after personal calibration on matched trials."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
import torch

from exp_band_readout import OUT as BAND, SOURCES, VIEWS
from exp_motor_training_day import OUT as MOTOR
from exp_direct_stage_fusion import (DATA, OLD, STAGE, SUBJECTS, labels, loss, read, source_hash,
                                     metrics, loadmat)
from exp_mixopt_d12 import apply_ea_to_numpy
from reproduce_shared_fusion import model_for, predict_deep

OUT = STAGE.parent/"matched_adaptation"
GRID = np.linspace(0,1,21).round(2)


def write(path,obj):
    with path.open("x") as fp:
        json.dump(obj,fp,allow_nan=False,indent=2)


def deep12(day):
    if day=="T":
        return np.load(OLD/"T_validation.npz")["deep12"]
    ckpt = torch.load(OLD/"T_shared_weights.pt",weights_only=False,map_location="cpu")
    model = model_for(12,"cpu").eval()
    model.load_state_dict(ckpt["bundle"]["deep"][12])
    blocks = []
    for person,ref in zip(SUBJECTS,ckpt["train_reference"]):
        path = DATA/f"BCIC_{person}_E.mat"
        assert source_hash(path)==read(STAGE/"selection.json")["inputs"][path.name]
        x = loadmat(path,variable_names=["x_test"])["x_test"].astype(float)
        blocks.append(apply_ea_to_numpy(x,ref.numpy()).astype(np.float32))
    return predict_deep(model,torch.from_numpy(np.concatenate(blocks)),"cpu")


def blend(p,q,w):
    return (1-w)*p+w*q


def key(y,p):
    return (-int((p.argmax(1)==y).sum()),float(loss(y,p)))


def score(y,people,base,p,seed):
    assert p.shape==(len(y),4) and np.isfinite(p).all() and p.min()>=0
    np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
    report = metrics(y,people,base,p)
    net = np.array([fix-new for _,fix,new in report["by_subject"]])
    report["net"] = net.tolist()
    if len(y)==2592:
        means = np.random.default_rng(seed).choice(net,(10000,9)).mean(1)
        report["paired_person_95_pp"] = np.percentile(means*100/288,[2.5,97.5]).tolist()
    return report


def logfit(x,y):
    # Positive weights for class evidence, fitted by T validation cross-entropy.
    res = minimize(lambda a: loss(y,softmax(x@a,axis=1)),np.ones(x.shape[-1])*.3,
                   method="L-BFGS-B",bounds=[(0,3)]*x.shape[-1])
    assert res.success
    return res.x.tolist()


def candidates(day,params,y=None):
    stage,motor,band = [np.load(root/f"{day}.npz") for root in (STAGE,MOTOR,BAND)]
    for block in (motor,band):
        np.testing.assert_array_equal(stage["index"],block["index"])
    p = {"original":stage["fusion"]}
    swapped = .5*(deep12(day)+motor["d18"])
    if day=="T":
        params["motor_weight"] = min(GRID,key=lambda w:key(y,blend(stage["classic"],swapped,w)))
        params["kernel"] = min((k for k in band.files if k.startswith("kernel_")),key=lambda k:loss(y,band[k]))
    p["motor"] = blend(stage["classic"],swapped,params["motor_weight"])
    p["kernel"] = band[params["kernel"]]
    if day=="T":
        params["blend_weights"] = {name:min(GRID,key=lambda w:key(y,blend(p[name],p["kernel"],w)))
                                   for name in ("original","motor")}
    for name,w in params["blend_weights"].items():
        p[name+"_kernel"] = blend(p[name],p["kernel"],w)
    if day=="T":
        params["shared"] = min(p,key=lambda name:key(y,p[name]))
    p["shared"] = p[params["shared"]]
    for model in ("original","motor","original_kernel","motor_kernel","shared"):
        base = p[model]
        if day=="T":
            params[model+"_calibration"] = {}
        settings = params[model+"_calibration"]
        for source in SOURCES:
            directions = stage["e2r_"+("other8" if source=="others" else source)]
            adjusted = softmax(np.log(base.clip(1e-12))+directions,axis=1)
            direct = band[source+"_0"]
            prefix = model+"_"+source+"_"
            p[prefix+"stage"] = adjusted
            p[prefix+"mix"] = blend(adjusted,direct,.35)
            p[prefix+"no_stage"] = blend(base,direct,.35)
            bank = np.stack([np.log(band[f"{source}_{j}"].clip(1e-12)) for j in range(7)],axis=-1)
            for name,n in (("broad",1),("rhythm",3),("bank",7)):
                x = np.concatenate((np.log(base.clip(1e-12))[...,None],directions[...,None],bank[:,:,:n]),axis=-1)
                if day=="T" and source=="own":
                    settings[name] = logfit(x,y)
                p[prefix+name] = softmax(x@settings[name],axis=1)
    if day=="T":
        params["personal"] = min((k for k in p if k.startswith("shared_own_")),key=lambda k:loss(y,p[k]))
    p["personal"] = p[params["personal"]]
    return p,stage["index"]


def main(seed):
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    sl = np.load(OLD/"T_validation.npz")
    y = sl["labels"]
    np.testing.assert_array_equal(labels("T")[sl["validation"]],y)
    params = dict(seed=seed,script=source_hash(Path(__file__)),
                  scope="post hoc development; selection on T validation, no E fitting",
                  inputs={k.name:{day:source_hash(k/f"{day}.npz") for day in ("T","E")}
                          for k in (STAGE,MOTOR,BAND)})
    pt,it = candidates("T",params,y)
    np.testing.assert_array_equal(it,sl["validation"])
    write(OUT/"selection.json",params)
    print("T",params["shared"],params["personal"],params["blend_weights"],flush=True)
    pe,ie = candidates("E",read(OUT/"selection.json"))
    np.testing.assert_array_equal(ie,np.arange(2592))
    for day,index,p in (("T",it,pt),("E",ie,pe)):
        with (OUT/f"{day}.npz").open("xb") as fp:
            np.savez_compressed(fp,index=index,**p)
    write(OUT/"frozen.json",{k:source_hash(OUT/k) for k in ("T.npz","E.npz","selection.json")})
    results = {}
    for day,p,index,target in (("T",pt,it,y),("E",pe,ie,labels("E"))):
        results[day] = {}
        for k,v in p.items():
            origin = k.split("_own_")[0].split("_others_")[0].split("_donor_")[0]
            base = p[origin] if origin!=k else p["shared"]
            m = score(target,index//288,base,v,seed)
            results[day][k] = m
            if k==origin or "_own_" in k:
                print(day,k,m["counts"],round(100*m["acc"],2),round(m["nll"],4),flush=True)
    write(OUT/"results.json",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True,choices=[42])
    main(parser.parse_args().seed)
