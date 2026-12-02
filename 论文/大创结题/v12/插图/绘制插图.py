from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

work = Path(__file__).resolve().parent
source_images = work.parent.parent / "v10" / "插图"
font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
bold = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
ink = "#1c252d"
blue = "#26597d"
teal = "#2e6c61"
muted = "#485660"
blue_fill = "#edf4fa"
teal_fill = "#edf6f2"

def canvas(height):
    fig = plt.figure(figsize=(11.7, height), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 11.7), ylim=(0, height))
    ax.axis("off")
    return fig, ax

def label(ax, x, y, value, *, color=ink, size=13, weight=False, ha="center", va="center"):
    ax.text(x, y, value, ha=ha, va=va, color=color, fontsize=1.15*size,
            fontproperties=bold if weight else font, linespacing=1.36, zorder=5)

def box(ax, x, y, width, height, value, *, color=blue, fill=blue_fill, size=13, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.04,rounding_size=0.07",
                               facecolor=fill, edgecolor=color, linewidth=1.25,
                               linestyle="--" if dashed else "-", zorder=2))
    label(ax, x+width/2, y+height/2, value, color=ink, size=size)

def arrow(ax, x1, y1, x2, y2, color=muted, dashed=False, scale=15):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=scale,
                                 shrinkA=0, shrinkB=0, color=color, linewidth=1.3,
                                 linestyle="--" if dashed else "-", zorder=3))

def save(fig, name):
    fig.savefig(work / name, dpi=250, facecolor="white")
    plt.close(fig)

fig, ax = canvas(4.55)
label(ax, 0.3, 4.21, "采集端", color=teal, weight=True, ha="left", size=14)
xs = [0.30, 3.26, 6.22, 9.19]
widths = [2.50, 2.50, 2.50, 2.22]
top = ["头型、头围和\n有发区接触", "中央区布点\n框架轮廓＋局部行程", "打印、装配\n两版结构迭代", "实物与\n短时试戴"]
lower = ["公开两日脑电\n九人、四类运动想象", "比较共用与\n本人类别特征", "整段与分窗\n共享解码", "本人模板校正\n同批试次对照"]
for items, y, color, fill in [(top, 3.23, teal, teal_fill), (lower, 0.34, blue, blue_fill)]:
    for x, width, value in zip(xs, widths, items):
        box(ax, x, y, width, 0.73, value, color=color, fill=fill, size=13.5)
    for j in range(3):
        arrow(ax, xs[j]+widths[j]+0.06, y+0.365, xs[j+1]-0.06, y+0.365, color)
label(ax, 0.30, 1.28, "解码端", color=blue, weight=True, ha="left", size=14)
box(ax, 2.19, 1.67, 7.32, 0.74, "待联合验证的接口　导联位置、参考、事件时间、记录质量",
    color=muted, fill="white", dashed=True, size=13.4)
arrow(ax, 5.85, 3.19, 5.85, 2.46, muted, dashed=True)
arrow(ax, 5.85, 1.63, 5.85, 1.12, muted, dashed=True)
save(fig, "项目研究路线.png")

def photo(fig, path, crop, position):
    area = fig.add_axes(position, zorder=1)
    area.imshow(Image.open(path).crop(crop))
    area.axis("off")

fig, ax = canvas(3.74)
photo(fig, source_images/"支架CAD整体视图.jpg", (80, 64, 660, 479), (0.016, .20, .32, .76))
photo(fig, source_images/"CAD安装细节.jpg", (591, 25, 1073, 435), (.35, .20, .29, .76))
ax.set_zorder(2)
ax.patch.set_visible(False)
label(ax, 2.08, 0.39, "（a）早期总成", size=13.2)
label(ax, 5.80, 0.39, "（b）探头安装位", size=13.2)
label(ax, 9.62, 0.39, "（c）目标布点区域", size=13.2)
ax.add_patch(Ellipse((9.62,2.05),2.28,2.42,facecolor="none",edgecolor=muted,lw=1.15))
ax.plot([9.44,9.62,9.80],[3.23,3.43,3.23],color=muted,lw=1.15)
ax.plot([8.49,8.31,8.24,8.44],[2.30,2.30,1.94,1.90],color=muted,lw=1.15)
ax.plot([10.75,10.93,11.00,10.80],[2.30,2.30,1.94,1.90],color=muted,lw=1.15)
ax.add_patch(Ellipse((9.62,2.06),1.98,1.27,facecolor=blue_fill,edgecolor=blue,
                     linestyle="--",lw=.8,zorder=1))
for x,y,site in [(8.95,1.84,"C3"),(9.62,1.84,"Cz"),(10.29,1.84,"C4"),(9.62,2.35,"FCz")]:
    ax.scatter(x,y,s=21,c=blue,zorder=3)
    label(ax,x,y+.22,site,size=10.6,color=blue)
save(fig, "支架总成与安装位.png")

fig, ax = canvas(4.6)
photo(fig, source_images/"电极与装配.jpg", (865, 21, 1235, 398), (0.022, .16, .30, .78))
ax.set_zorder(2)
ax.patch.set_visible(False)
label(ax, 1.98, 0.36, "（a）样机上的电极组件", size=13.2)
label(ax, 7.60, 0.36, "（b）轴向补偿示意（不按比例）", size=13.2)
ax.plot([4.00,4.00],[.72,4.20],color="#a3aeb4",lw=.9)
ax.add_patch(Rectangle((4.68,3.62), 5.72,.27,fc="#e0e7e9",ec=muted,lw=1.1))
label(ax,7.53,4.16,"同一架体上的两个安装位",size=13,color=muted)
for center, scalp, value in [(6.15,2.00,"局部间隙较小"),(8.9,1.42,"局部间隙较大")]:
    ax.add_patch(Rectangle((center-.36,3.12),.72,.50,fc="#e0e7e9",ec=muted,lw=1.1))
    spring_x = [center]+[center+(.13 if i%2==0 else -.13) for i in range(6)]+[center]
    spring_top = 3.16
    tip = scalp+.32
    spring_y = [spring_top-i*(spring_top-tip)/7 for i in range(8)]
    ax.plot(spring_x,spring_y,color=teal,lw=1.75,solid_capstyle="round")
    ax.add_patch(Rectangle((center-.31,tip-.11),.62,.11,fc=teal,ec=teal))
    for dx in [-.22,0,.22]:
        ax.plot([center+dx,center+dx],[scalp+.04,tip-.09],lw=2.2,color=teal,solid_capstyle="round")
    ax.plot([center-.70,center,center+.70],[scalp-.13,scalp+.04,scalp-.13],color=ink,lw=1.3)
    ax.annotate("", (center+.49,scalp+.06), (center+.49,3.11),
                arrowprops={"arrowstyle":"<->","color":muted,"lw":1.05})
    label(ax,center,.88,value,size=12.8)
label(ax,10.55,1.44,"头皮",ha="left",size=12.5)
label(ax,10.55,3.52,"安装轴向",ha="left",size=12.5,color=muted)
save(fig, "电极装配与轴向补偿.png")

fig, ax = canvas(5.95)
label(ax, .28, 5.61, "共享解码", color=blue, weight=True, ha="left", size=14)
box(ax, .25, 3.98, 1.52, .79, "同一试次\n22 导联", size=12.6)
box(ax, 2.08, 4.91, 3.24, .70, "整段经典分支\n438 点协方差 → 对数坐标 → LDA", size=12)
box(ax, 2.08, 3.48, 3.24, 1.01, "分窗深度分支（d12、d18）\n时空卷积 → 4 窗协方差\n→ 流形注意力 → 分类", size=12)
box(ax, 6.13, 3.98, 2.35, .84, "共享四类概率\n经典 35%＋深度 65%", size=12.5)
for y in (5.26, 3.98):
    ax.plot([1.82,1.90,1.90],[4.37,4.37,y],lw=1.15,color=blue)
    arrow(ax,1.90,y,2.03,y,blue)
for y in (5.26,3.98):
    ax.plot([5.37,5.72,5.72],[y,y,4.40],lw=1.15,color=blue)
arrow(ax,5.72,4.40,6.08,4.40,blue)
label(ax,.28,2.91,"个人校正",color=teal,weight=True,ha="left",size=14)
box(ax,.25,1.62,2.43,.85,"本人 T 日训练折\n估计四类分窗模板",color=teal,fill=teal_fill,size=12.4)
box(ax,3.14,1.62,2.33,.85,"按本人模板读取\n该试次的四类分数",color=teal,fill=teal_fill,size=12.4)
box(ax,5.99,1.62,2.49,.85,"按逐人增益校正\n共享四类概率",color=teal,fill=teal_fill,size=12.4)
box(ax,9.02,1.62,2.43,.85,"混合双脚概率后\n输出个人预测",color=teal,fill=teal_fill,size=12.4)
arrow(ax,2.72,2.05,3.09,2.05,teal)
arrow(ax,5.51,2.05,5.94,2.05,teal)
arrow(ax,8.52,2.05,8.97,2.05,teal)
arrow(ax,4.31,3.43,4.31,2.51,teal)
label(ax,4.48,2.98,"取 d12 的窗协方差",ha="left",size=11.3,color=teal)
arrow(ax,7.20,3.93,7.20,2.51,blue)
ax.plot([8.54,10.20],[4.40,4.40],lw=1.1,color=blue)
arrow(ax,10.20,4.40,10.20,2.51,blue)
label(ax,10.34,3.46,"共享双脚\n概率",ha="left",size=11.3,color=blue)
label(ax,5.85,.72,"T 日验证确定融合、增益及双脚混合权重，冻结后在同批历史 E 日试次上评价。",
      size=12.4,color=muted)
save(fig, "共享解码与个人校正.png")
