"""Show the five paired scaffold splits and the contribution of each change."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/"results"


def main():
    d=pd.read_csv(OUT/"per_repeat.csv").query(
        "scheme=='fixed' and case=='original' and protocol=='scaffold5'")
    zh="Microsoft YaHei" in {x.name for x in fontManager.ttflist}
    plt.rcParams.update({"font.family":"Microsoft YaHei" if zh else "DejaVu Sans","font.size":10})
    models=["dmpnn_rank","legacy_quarter","fp_gain","intercept_fp","fixed_mix","nested_mix","gated"]
    labels=(["原排序融合","原融合，图权重 0.25","原指纹先验","指纹加截距","固定复合核","嵌套复合核","嵌套核加受限图修正"] if zh else
            ["Old ranker","Old, graph × 0.25","FP prior","FP + intercept","Fixed mixture","Nested mixture","Nested + graph"])
    colors=["#657489"]*4+["#00796B","#3359A1","#A05A27"]
    dark="#142D42";muted="#506479"
    fig,axs=plt.subplots(1,3,figsize=(12.4,5.55))
    fig.subplots_adjust(left=.2,right=.94,top=.74,bottom=.18,wspace=.47)
    fig.text(.04,.91,"未见骨架上，复合核改善了快响应探针筛选" if zh else
             "Screening fast probes on held-out scaffolds",fontsize=17,color=dark,weight="bold")
    fig.text(.041,.835,"原始文献时间   /   骨架五折，重复五次   /   每次分折共选 30 个不同分子" if zh else
             "Original reported times   /   Scaffold 5-fold, five repeats   /   30 unique picks per repeat",
             color=muted,fontsize=10.5)
    names=(["快响应命中数 ↑","前段 NDCG ↑","慢响应误选数 ↓"] if zh else
           ["Fast hits ↑","NDCG ↑","Slow picks ↓"])
    for j,(ax,col,limits) in enumerate(zip(axs,["hits30","ndcg30","very_slow30"],[(19,28),(.59,.92),(-.5,9)])):
        ax.set_xlim(*limits)
        ax.set_ylim(-.6,len(labels)-.4)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.grid(axis="x",color="#D5E1E9",lw=.75)
        ax.tick_params(length=0,labelcolor=muted,labelsize=9,pad=7)
        ax.set_title(names[j],loc="left",color=dark,pad=10,weight="bold",fontsize=11)
        for i,(m,color) in enumerate(zip(models,colors)):
            v=d[d.method==m].sort_values("seed")[col].to_numpy()
            y=len(labels)-i-1
            if v.min()<limits[0] or v.max()>limits[1]:
                ax.set_xlim(min(ax.get_xlim()[0],v.min()-.03),max(ax.get_xlim()[1],v.max()+.03))
            if j==0:
                ax.text(-.05,y,labels[i],va="center",ha="right",color=color,
                        transform=ax.get_yaxis_transform(),fontsize=10)
            if i>=4:
                ax.axhspan(y-.46,y+.46,color=color,alpha=.045,lw=0)
            ax.plot([v.min(),v.max()],[y,y],lw=1.4,color=color,alpha=.4)
            ax.scatter(v,y+np.linspace(-.16,.16,len(v)),s=20,c=color,alpha=.45,edgecolors="none")
            ax.scatter(v.mean(),y,marker="D",s=58,color=color,edgecolors="white",lw=.8,zorder=4)
            ax.text(1.035,y,f"{v.mean():.3f}" if j==1 else f"{v.mean():.1f}",color=color,
                    weight="bold",va="center",transform=ax.get_yaxis_transform())
    fig.text(.041,.046,"圆点代表每次划分，菱形和数字表示均值，横线为观察范围。快响应 ≤60 s，慢响应误选按 ≥180 s 计。"
             if zh else "Dots show repeats, diamonds show means, lines show ranges. Fast ≤60 s, very slow ≥180 s.",
             fontsize=9.4,color=muted)
    fig.savefig(OUT/"scaffold.png",dpi=132,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
