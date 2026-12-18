"""Figures for the IV-2a central power experiments. Read completed predictions only."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from audit_cz_direction import OUT as SIGN
from audit_central_power_profiles import OUT as CHECK
from exp_central_power_profiles import OUT as PROFILES, read, source_hash, write

OUT = PROFILES.parent / "central_power_figures"
NAVY, GREY, SEA, GOLD = "#17344f", "#445967", "#007569", "#ad4b1a"
BLUE, PALE = "#215887", "#e8eff4"
plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
                     "font.size": 10.5, "text.color": NAVY, "axes.labelcolor": GREY,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": GREY,
                     "axes.unicode_minus": False, "pdf.fonttype": 42})


def finish(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=360)
    fig.savefig(OUT / (name + ".pdf"))
    plt.close(fig)


def direction(stats, pos, base, test_y):
    fig = plt.figure(figsize=(8.85, 4.4))
    fig.text(.005,.93,"(a)  Cz 局部 β 功率差（双脚减舌）",fontsize=12,weight="bold")
    fig.text(.498,.93,"(b)  Cz 功率偏高时的两次判别",fontsize=12,weight="bold")
    ax = fig.add_axes([.067,.141,.385,.686])
    for s, (u,v) in enumerate(stats["local"]["feet_minus_tongue_db"]):
        if s in (1,6):
            ax.axhspan(s-.46,s+.46,fc=PALE, zorder=-1)
        ax.plot([u,v],[s-.13,s+.13],c="#98b0bf",lw=1)
        ax.scatter(u,s-.13,s=34,marker="o",facecolor="white",edgecolor=BLUE,lw=1.55,zorder=3,
                   label="训练日" if not s else None)
        ax.scatter(v,s+.13,s=30,marker="D",facecolor=SEA,edgecolor="white",lw=.4,zorder=3,
                   label="测试日" if not s else None)
    ax.axvline(0,lw=1,color=GREY,zorder=0)
    ax.set_yticks(range(9),[f"S{i:02}" for i in range(1,10)])
    ax.set_ylim(8.6,-.6)
    ax.set_xticks([-2,-1,0,1,2,3,4])
    ax.set_xlim(-2.6,4.35)
    ax.set_xlabel("两类平均功率之差（dB）",labelpad=3)
    ax.grid(axis="x",color=PALE,lw=.65)
    ax.set_axisbelow(True)
    ax.spines[["top","left","right"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,.98),frameon=False,
              handlelength=1, borderaxespad=0, columnspacing=1.3)
    for row,j in enumerate((288+159,6*288+61)):
        u,v = base["shared"][j],pos["local_shared_own"][j]
        assert v.argmax()==test_y[j] and u.argmax()!=test_y[j]
        y0=.516-row*.40
        ax = fig.add_axes([.574,y0,.419,.228])
        ax.set_xlim(0,.63)
        ax.set_ylim(-.55,1.52)
        ax.set_yticks([1,0],["双脚","舌"])
        ax.tick_params(length=0)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        title=f"S{j//288+1:02}   实际为{['双脚','舌'][row]}想象     z = +{pos['local_z'][j]:.2f}"
        fig.text(.505,y0+.26,title,weight="bold",fontsize=11)
        for k, (p,lab,col) in enumerate(((u,"共享模型","#b4c5d3"),(v,"方向校正",SEA))):
            for i in range(2):
                yy=1-i+.198-.396*k
                ax.barh(yy,p[2+i],height=.30,color=col,label=lab if i==0 else None)
                ax.text(p[2+i]+.012,yy,f"{p[2+i]:.3f}",va="center",fontsize=10,
                        color=GREY if k==0 else SEA)
        if row:
            ax.legend(ncol=2,loc="upper center",bbox_to_anchor=(.41,-.015),frameon=False,
                      handlelength=1.2, borderaxespad=0, columnspacing=1.2)
    finish(fig, "direction")


def profiles(stats, train):
    fig = plt.figure(figsize=(8.85,4.55))
    fig.text(.008,.929,"(a)  各任务相对本人平均水平的功率变化",fontsize=11.6,weight="bold")
    fig.text(.523,.929,"(b)  双脚与舌的判别分差",fontsize=11.6,weight="bold")
    cmap = LinearSegmentedColormap.from_list("pair",[GOLD, "#f9faf9", SEA])
    for i,s in enumerate((1,6)):
        case=stats["central"]["examples"][i]
        bands=stats["central"]["chosen"][s]
        a = np.stack([train["central_own"][s,:,j,b] for j,b in enumerate(bands)],axis=1)
        y0=.526-i*.432
        ax=fig.add_axes([.104,y0,.341,.262])
        ax.imshow(a,aspect="auto",cmap=cmap,vmin=-.95,vmax=.95)
        ax.set_xticks(range(3),[site+" "+("μ","β")[b] for site,b in zip(["C3","Cz","C4"],bands)])
        ax.set_yticks(range(4),["左手","右手","双脚","舌"])
        ax.xaxis.tick_top()
        ax.tick_params(length=0,pad=3)
        ax.spines[:].set_visible(False)
        fig.text(.006,y0+.295,f"S{s+1:02}",weight="bold",fontsize=11.5)
        for (k,j),v in np.ndenumerate(a):
            label = "0.00" if abs(v)<.005 else f"{v:+.2f}".replace("-","−")
            ax.text(j,k,label,ha="center",va="center",fontsize=10,
                    color="white" if abs(v)>.54 else NAVY)
        ax=fig.add_axes([.629,y0-.009,.361,.286])
        ax.set_xlim(-.45,.45)
        ax.set_ylim(-.5,2.55)
        ax.spines[:].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([2,1,0],["原预测","加入两侧","再加 Cz"])
        ax.tick_params(length=0)
        ax.axvline(0,color=GREY,lw=.8,zorder=1)
        for j,k in enumerate(("base","drop_Cz","full")):
            p=case["probabilities"][k]
            x=np.log(p[2]/p[3])
            col=SEA if x>=0 else GOLD
            ax.barh(2-j,x,height=.46,color=col,zorder=2)
            ax.text(x+np.sign(x)*.017,2-j,f"{x:+.3f}".replace("-","−"),color=col,va="center",
                    ha="left" if x>0 else "right",fontsize=10)
        fig.text(.523,y0+.299,f"S{s+1:02}   第 {case['trial']} 条   实际为{['双脚','舌'][i]}想象",weight="bold")
    fig.text(.27,.016,"单位为本人同类试次的标准差",ha="center",color=GREY,fontsize=10)
    fig.text(.69,.016,"← 倾向舌",ha="center",color=GOLD,fontsize=10)
    fig.text(.912,.016,"倾向双脚 →",ha="center",color=SEA,fontsize=10)
    finish(fig, "profiles")


def people_table(stats, pos, train, base, y, band):
    # Separate training descriptors from second-day diagnostics. No fitting here.
    delta = stats["local"]["feet_minus_tongue_db"]
    beta = np.log(band["own_2"].clip(1e-12))
    contrast = beta[:, 2]-beta[:, 3]
    power = base["central"][:, 1, 1]
    sites = ("C3", "Cz", "C4")
    with (OUT / "profiles.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["被试", "训练日Cz局部β功率差（双脚减舌，dB）", "功率偏高时支持",
                         "测试日同项功率差（dB）", "个人方向较共享预测净增正确数",
                         "三处相对功率较联合校正净增正确数",
                         "双脚试次Cz相对β功率与β模板分差的相关系数", "舌试次同项相关系数"] +
                        [s+"相对功率"+k for s in sites for k in
                         ("频带", "左手标准化均值", "右手标准化均值", "双脚标准化均值", "舌标准化均值")])
        for i in range(9):
            sel = base["index"]//288==i
            def correct(p):
                return int((p[sel].argmax(1)==y[sel]).sum())
            row = [f"S{i+1:02}", round(delta[i][0],4), "双脚" if delta[i][0]>0 else "舌",
                   round(delta[i][1],4), correct(pos["local_shared_own"])-correct(base["shared"]),
                   correct(base["personal_central_strongest_own"])-correct(base["personal"])]
            for j in (2,3):
                which = sel & (y==j)
                assert which.sum()==72
                row.append(round(np.corrcoef(power[which],contrast[which])[0,1],4))
            for s,b in enumerate(stats["central"]["chosen"][i]):
                row.extend([("μ","β")[b], *train["central_own"][i,:,s,b].round(4)])
            writer.writerow(row)


def main(seed):
    OUT.mkdir(exist_ok=True)
    stats = read(CHECK / "results.json")
    assert stats["seed"] == seed
    files = [CHECK / "results.json", SIGN / "E.npz", PROFILES / "T.npz", PROFILES / "E.npz",
             PROFILES.parent / "matched_outcomes/E.npz", PROFILES.parent / "band_readout/E.npz"]
    pos, train, base, matched, band = [np.load(f) for f in files[1:]]
    np.testing.assert_array_equal(band["index"], matched["index"])
    np.testing.assert_array_equal(pos["index"], matched["index"])
    np.testing.assert_array_equal(base["index"], matched["index"])
    direction(stats,pos,base,matched["labels"])
    profiles(stats,train)
    people_table(stats,pos,train,base,matched["labels"],band)
    print("Two illustrations based on saved IV-2a scores. Examples selected for explanation.")
    write(OUT / "sources.json", dict(inputs={str(f.relative_to(OUT.parent)):source_hash(f) for f in files},
                                     script=source_hash(Path(__file__)), seed=seed,
                                     cases=[[2,160],[7,62],[2,284],[7,245]]))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    main(parser.parse_args().seed)
