"""Reconstruct the selected probabilities and compare personal information at fixed weight."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from exp_matched_adaptation import (BAND,GRID,OLD,OUT as CAL,STAGE,key,labels,read,score,source_hash,write)
from exp_matched_hybrid import OUT as HYB

OUT = HYB.parent/"matched_outcomes"


def main(seed):
    OUT.mkdir(exist_ok=True)
    for folder in (CAL,HYB):
        for k,digest in read(folder/"frozen.json").items():
            assert source_hash(folder/k)==digest
    for folder in (BAND,STAGE,OLD.parent/"matched_individual",CAL):
        for k,digest in read(HYB/"selection.json")["sources"][folder.name].items():
            assert source_hash(folder/k)==digest
    split = np.load(OLD/"T_validation.npz")
    np.testing.assert_array_equal(np.r_[split["validation"],split["train"]],
                                  np.random.default_rng(seed).permutation(2592))
    cp = read(CAL/"selection.json")
    a = np.array(cp["shared_calibration"]["bank"])
    w = read(HYB/"selection.json")["accuracy_weight"]
    result = {}
    for day in ("T","E"):
        b,c,h,s = [np.load(folder/f"{day}.npz") for folder in (BAND,CAL,HYB,STAGE)]
        rows = split["validation"] if day=="T" else np.arange(2592)
        for block in (b,c,h,s):
            np.testing.assert_array_equal(block["index"],rows)
        y = labels(day)[rows]
        if day=="T":
            best = min(GRID,key=lambda r:key(y,(1-r)*c["personal"]+r*h["individual"]))
            assert best==w
        else:
            for subject in range(9):
                np.testing.assert_array_equal(np.bincount(y[rows//288==subject]),[72]*4)
        # Product of class supports is equivalent to the normalized log-linear score.
        p = .75*c["motor"]+.25*b["kernel_bank_whole"]
        np.testing.assert_allclose(p,h["shared"])
        arms = {"shared":p,"individual":h["individual"],"calibrated":h["calibrated"]}
        for windows,bands,name in (("own","own","full"),("own",None,"windows"),
                                    (None,"own","bands"),(None,None,"scaled"),
                                    ("other8","others","other8"),("donor","donor","donor"),
                                    ("own","others","swap_bands"),("other8","own","swap_windows")):
            support = p.clip(1e-12)**a[0]
            if windows:
                support *= np.exp(a[1]*s["e2r_"+windows])
            if bands:
                for j in range(7):
                    support *= b[f"{bands}_{j}"].clip(1e-12)**a[j+2]
            q = support/support.sum(1,keepdims=True)
            if name=="full":
                np.testing.assert_allclose(q,c["personal"],atol=1e-12)
            arms[name] = (1-w)*q+w*h["individual"]
        arms["unadjusted"] = (1-w)*p+w*h["individual"]
        np.testing.assert_allclose(arms["full"],h["accuracy"],atol=1e-12)
        with (OUT/f"{day}.npz").open("xb") as fp:
            np.savez_compressed(fp,index=rows,labels=y,**arms)
        result[day] = {}
        for name,v in arms.items():
            m = score(y,rows//288,p,v,seed)
            extra = score(y,rows//288,v,arms["full"],seed)
            result[day][name] = m
            result[day]["full_vs_"+name] = extra
            print(day,name,m["counts"],round(m["acc"]*100,2),extra["counts"],extra["net"])
        assert result[day]["full"]["counts"][0]==(314 if day=="T" else 1992)
    write(OUT/"results.json",result)
    write(OUT/"audit.json",dict(script=source_hash(Path(__file__)),seed=seed,individual_weight=w,
          scope="retrospective IV-2a development comparisons, coefficients fixed",
          source=source_hash(HYB/"frozen.json"),results=source_hash(OUT/"results.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True,choices=[42])
    main(parser.parse_args().seed)
