"""Figures for calibration sample size and the proposed eight-channel layouts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"results"
FONT = "/mnt/c/Windows/Fonts/msyh.ttc"
BOLD = "/mnt/c/Windows/Fonts/msyhbd.ttc"
ink, grid = "#192e38", "#d8e0e2"
teal, orange, blue = "#007369", "#b04a0c", "#405382"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#839299","xtick.color":ink,"ytick.color":ink,
                     "axes.labelcolor":ink,"text.color":ink,"axes.axisbelow":True})


def font(size=10,bold=False):
    return FontProperties(fname=BOLD if bold else FONT,size=size)


def budget():
    base=ROOT/"group_reliability"
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.34))
    levels=np.arange(4,21,4)
    handles=[]
    for i,(name,label,c,m,style) in enumerate([("IV","IV-2a",teal,"o","-"),("MI4","MI4",orange,"s","--"),
                                                ("IIIa","IIIa",blue,"^",":")]):
        data=json.loads((base/(name+".json")).read_text())
        vals=[data[str(n)] for n in levels]
        w=[np.mean(v["weights"],0)[2] for v in vals]
        handles+=ax[0].plot(levels,w,marker=m,lw=1.65,color=c,label=label,ls=style,ms=5)
        diff=[v["scores"]["own"] for v in vals]
        y=-100*np.array([a["delta"] for a in diff])
        ci=-100*np.array([a["ci"] for a in diff])
        ax[1].errorbar(levels+(i-1)*.68,y,yerr=np.abs(y-ci.T),capsize=2.2,color=c,fmt=m,ms=5,lw=1.15)
    for a,title in zip(ax,["(a)  本人模板权重","(b)  相对仅用本人模板的增量（百分点）"]):
        a.set_xticks(levels)
        a.set_xlim(2.3,21.7)
        a.set_xlabel("每人每类校准试次数",fontproperties=font())
        a.grid(axis="y",color=grid,lw=.65)
        a.set_title(title,fontproperties=font(10.4,True),pad=10)
        a.tick_params(length=2)
    ax[0].set_ylim(0,1)
    ax[1].axhline(0,color=ink,lw=.85)
    ax[1].set_ylim(-1,5.4)
    fig.legend(handles=handles,loc="lower center",frameon=False,ncol=3,bbox_to_anchor=(.5,-.015))
    fig.subplots_adjust(left=.055,right=.985,bottom=.27,top=.863,wspace=.21)
    fig.savefig(base/"calibration.png",dpi=420)
    plt.close(fig)


def channels():
    base=ROOT/"calibration_budget"
    names=json.loads((base/"config.json").read_text())["montage"]
    fig,axes=plt.subplots(2,2,figsize=(7.2,4.38),gridspec_kw={"height_ratios":[1.12,1]})
    points={f"{row}{ch}":(x,y) for row,y in [("FC",1),("C",0),("CP",-1)]
            for ch,x in zip(["5","3","1","z","2","4","6"],range(-3,4))
            if row=="C" or abs(x)<3}
    for a,key,title in zip(axes[0],("sagittal","lateral"),("(a)  向前、后扩展","(b)  沿中央区横向扩展")):
        a.set_title(title,fontproperties=font(11,True),pad=3)
        for label,(x,y) in points.items():
            if label not in names[key]:
                a.scatter(x,y,s=12,color="#bdcacd")
                continue
            a.scatter(x,y,s=505,color=ink if label in names["core"] else teal)
            a.text(x,y,label,ha="center",va="center",color="white",size=8.7,weight="bold")
        a.set(xlim=(-3.65,3.65),ylim=(-1.57,1.57),aspect="equal")
        a.axis("off")
    for a,name,title in zip(axes[1],("IV","MI4"),("(c)  IV-2a","(d)  MI4")):
        data=json.loads((base/(name+".json")).read_text())
        for j,key in enumerate(["core","sagittal","lateral","all"]):
            x=100*data[key]["mean"]
            a.plot([34,x],[j,j],lw=2,color=grid)
            a.scatter(x,j,c=teal if j in (1,2) else ink,s=37)
            a.text(x+1.6,j,f"{x:.2f}",va="center",size=9.5)
        a.set(ylim=(3.5,-.5),xlim=(34,76),xticks=[40,50,60,70])
        a.set_title(title,fontproperties=font(10.5,True),pad=5)
        a.set_yticks(np.arange(4),["四点","前后八点","横向八点","同名22点"],fontproperties=font(9.5))
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y",length=0)
        a.tick_params(axis="x",length=2)
        a.set_xlabel("四类平均召回率（%）",fontproperties=font(10))
        a.grid(axis="x",color=grid,lw=.6)
    fig.subplots_adjust(left=.03,right=.99,bottom=.135,top=.92,hspace=.28,wspace=.12)
    for a in axes[1]:
        box=a.get_position()
        a.set_position([box.x0+.083,box.y0,box.width-.086,box.height])
    fig.savefig(base/"sites.png",dpi=420)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",required=True,type=int,choices=[42])
    parser.parse_args()
    budget()
    channels()
