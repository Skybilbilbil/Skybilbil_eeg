"""IV-2a paired results for the manuscript and the project presentation."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_calibration_budget import font, ink, teal, blue, grid

RES = Path(__file__).resolve().parents[1]/"results"
OUT = RES/"matched_figure"


def plot(slide):
    d = np.load(RES/"matched_outcomes/E.npz")
    y = d["labels"]
    np.testing.assert_array_equal(d["index"],np.arange(2592))
    before,after = [d[k].argmax(1)==y for k in ("shared","full")]
    assert (int(before.sum()),int(after.sum()))==(1759,1992)
    f = plt.figure(figsize=(11.2,6.3) if slide else (7.5,4.15),facecolor="white")
    mul = 1.32 if slide else 1
    def label(x,start,text,size,bold=False,color=ink,align="left"):
        f.text(x,start,text,fontproperties=font(size*mul,bold),color=color,ha=align,va="center")
    if slide:
        label(.04,.931,"IV-2a 九人四分类",14,True,blue)
        label(.04,.838,"共享预测 67.86%   →   个体化解码 76.85%",20,True)
        label(.04,.756,"次日 2,592 条试次中，九人准确率均提高，共改对 356 条，新增错误 123 条，净多判对 233 条。",11)
        label(.04,.040,"同一批被试的跨日开发比较，个人参数来自训练日标注。",9,False,blue)
    top = .59 if slide else .775
    bottom = .20 if slide else .15
    label(.035,top+.075,"（a）逐人准确率",10.5,True)
    label(.55,top+.075,"（b）各类召回率",10.5,True)
    handles = [Line2D([],[],marker=mark,markerfacecolor=fc,markeredgecolor=col,
                      markersize=6*mul,linestyle="none",label=text)
               for mark,fc,col,text in (("o","white",blue,"无校正共享模型"),
                                        ("D",teal,teal,"完整个体化模型"))]
    f.legend(handles=handles,loc="center",bbox_to_anchor=(.76,.93) if slide else (.50,.953),
             ncol=2,frameon=False,prop=font(10*mul),handletextpad=.4,columnspacing=2.6)
    for group in ("subject","class"):
        by_person = group=="subject"
        tags = [f"S{i:02d}" for i in range(1,10)] if by_person else ["左手","右手","双脚","舌"]
        ids = d["index"]//288 if by_person else y
        n = 288 if by_person else 648
        delta = np.bincount(ids,weights=after.astype(int)-before.astype(int)).astype(int)
        assert np.all(np.bincount(ids)==n) and delta.sum()==233
        left,width = (.099,.33) if by_person else (.615,.292)
        ax = f.add_axes([left,bottom,width,top-bottom])
        xi = np.arange(len(tags))
        a,b = [100*np.bincount(ids,weights=z)/n for z in (before,after)]
        for j in xi:
            ax.plot([a[j],b[j]],[j,j],lw=2.2*mul,color="#9eb6bf",zorder=2)
            ax.text(1.065,j,f"+{delta[j]}",transform=ax.get_yaxis_transform(),va="center",
                    ha="left",color=teal,fontweight="bold",fontsize=9*mul)
        ax.scatter(a,xi,marker="o",s=30*mul**2,facecolor="white",edgecolor=blue,lw=1.35*mul,zorder=3)
        ax.scatter(b,xi,marker="D",s=23*mul**2,color=teal,zorder=4)
        if not by_person:
            for j in xi:
                for num,offset,col in ((a[j],-1,blue),(b[j],1,teal)):
                    ax.annotate(f"{num:.1f}",(num,j),xytext=(offset*3*mul,10*mul),
                                textcoords="offset points",color=col,ha="center",fontsize=8.7*mul)
        ax.set_xlim((45,95) if by_person else (55,90))
        ax.set_ylim(len(tags)-.48,-.53 if by_person else -.78)
        ax.set_yticks(xi,labels=tags,fontproperties=font(9.5*mul))
        ax.set_xticks(np.arange(50,91,10) if by_person else np.arange(60,91,10))
        ax.tick_params(axis="x",labelsize=8.6*mul,length=0)
        ax.tick_params(axis="y",length=0,pad=6)
        ax.set_xlabel("准确率（%）" if by_person else "召回率（%）",fontproperties=font(9*mul),labelpad=3)
        ax.grid(axis="x",color=grid,lw=.7)
        ax.spines["left"].set_visible(False)
        ax.text(1.13,1.055,"净增（条）",transform=ax.transAxes,fontproperties=font(8.6*mul),
                ha="center",va="bottom",color=teal)
        print(group,"net",delta.tolist())
    f.savefig(OUT/("briefing.png" if slide else "paired.png"),dpi=300)
    plt.close(f)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True,choices=[42])
    parser.parse_args()
    OUT.mkdir(exist_ok=True)
    plot(False)
    plot(True)
