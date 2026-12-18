"""Fit the project's individual MAtt comparator on exactly the shared T split."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch
from torch.nn.functional import cross_entropy

from exp_individual_csp_init import (DATA,EPOCHS,MixOptimizer,SUBJECTS,load_training,
                                     make_model,probabilities,protocol,use_batched)

RES = Path(__file__).resolve().parents[1]/"results"
OUT = RES/"matched_individual"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(seed):
    torch.set_num_threads(2)
    use_batched(True)
    OUT.mkdir(exist_ok=True)
    split = RES/"shared_training_day/T_validation.npz"
    cache = np.load(split)
    tr,va = cache["train"],cache["validation"]
    np.testing.assert_array_equal(np.r_[va,tr],np.random.default_rng(seed).permutation(2592))
    hashes = json.loads((RES/"stage_transfer/selection.json").read_text())["inputs"]
    manifest = dict(seed=seed, split=sha(split), sources=hashes, script=sha(Path(__file__)),
                    library=sha(Path(__file__).with_name("exp_individual_csp_init.py")),
                    epochs=EPOCHS, optimizer=protocol()["optimizer"], selections={},
                    scope="individual MAtt, fixed T split, all nine, historical development")
    val = np.zeros((len(va),4))
    for sub in SUBJECTS:
        src = DATA/f"BCIC_S{sub:02d}_T.mat"
        assert sha(src)==hashes[src.name]
        raw,y,_,_ = load_training(sub)
        rows = tr[tr//288==sub-1]%288
        keep = va//288==sub-1
        held = va[keep]%288
        np.testing.assert_array_equal(cache["labels"][keep],y[held])
        np.testing.assert_array_equal(np.sort(np.r_[rows,held]),np.arange(288))
        x = torch.tensor(raw[:,None],device="cuda")
        target = torch.tensor(y,device="cuda")
        model = make_model(seed)
        opt = MixOptimizer(torch.optim.Adam(model.parameters(),lr=5e-4,weight_decay=.1))
        rng = np.random.default_rng(seed)
        best = np.inf
        curve = []
        for epoch in range(1,EPOCHS+1):
            model.train()
            order = rng.permutation(rows)
            for start in range(0,len(order),128):
                index = order[start:start+128]
                opt.zero_grad()
                loss = cross_entropy(model(x[index]),target[index])
                if not torch.isfinite(loss):
                    raise FloatingPointError((sub,epoch))
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                score = float(cross_entropy(model(x[held]),target[held]))
            curve.append(score)
            if score < best:
                best,state,chosen = score,deepcopy(model.state_dict()),epoch
        model.load_state_dict(state)
        val[keep] = probabilities(model,x[held])
        ckpt = OUT/f"S{sub:02d}.pt"
        with ckpt.open("xb") as fp:
            torch.save(state,fp)
        manifest["selections"][sub] = dict(epoch=chosen,nll=best,sha256=sha(ckpt),curve=curve)
        print(sub,len(rows),chosen,best,int((val[keep].argmax(1)==y[held]).sum()),flush=True)
    with (OUT/"T.npz").open("xb") as fp:
        np.savez_compressed(fp,index=va,individual=val)
    with (OUT/"selection.json").open("x") as fp:
        json.dump(manifest,fp,indent=2,allow_nan=False)
    pred = []
    for sub in SUBJECTS:
        src = DATA/f"BCIC_S{sub:02d}_E.mat"
        assert sha(src)==hashes[src.name]
        x = loadmat(src,variable_names=["x_test"])["x_test"][:,:,124:562].astype(np.float32)
        model = make_model(seed)
        model.load_state_dict(torch.load(OUT/f"S{sub:02d}.pt",weights_only=True))
        pred.append(probabilities(model,torch.tensor(x[:,None],device="cuda")))
    with (OUT/"E.npz").open("xb") as fp:
        np.savez_compressed(fp,index=np.arange(2592),individual=np.concatenate(pred).astype(float))
    print("Saved T and E probabilities before scoring.", flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",required=True,type=int,choices=[42])
    main(parser.parse_args().seed)
