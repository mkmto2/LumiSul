"""Create the figure and local structure browser from the saved analysis tables."""
from pathlib import Path
import json
import os
import re
import tempfile

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/'lumisul_site_plot'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager

TEAL, BLUE, RUST, INK, MUTED, GRID = '#00796f', '#345b93', '#bc502a', '#142c3b', '#506777', '#dce7e8'
LABELS = ['加权 $f^+$', '加权 $f^-$', '双描述符', '局部亲电指数', 'ADCH 电荷', 'CM5 电荷',
          'LUMO 贡献', 'HOMO 贡献', 'LUMO 与 HOMO 贡献差', 'Mayer 总价', '原子表面平均静电势',
          '原子表面积', 'C=C 键级', '两端 ADCH 电荷差', '两端加权 $f^+$ 差', '两端 LUMO 贡献差']


def figure():
    m = pd.read_csv(HERE / 'molecules.csv')
    s = pd.read_csv(HERE / 'associations.csv')
    c = m[m.site_bond == 'C=C']
    if Path('C:/Windows/Fonts/msyh.ttc').exists():
        fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                         'font.size':11, 'text.color':INK, 'axes.labelcolor':INK,
                         'xtick.color':MUTED, 'ytick.color':INK, 'axes.unicode_minus':False,
                         'axes.spines.top':False, 'axes.spines.right':False, 'axes.edgecolor':GRID,
                         'mathtext.fontset':'dejavusans', 'svg.fonttype':'path'})
    fig = plt.figure(figsize=(14, 9.3), facecolor='white')
    fig.text(.047,.943,'亚硫酸盐探针的反应位点与响应时间',size=22,weight='bold')
    fig.text(.047,.901,'94 个独立分子   /   反应前波函数   /   由产物新增 C–S 键定位加成碳', color=MUTED,size=12)
    fig.text(.955,.939,'LumiSul   /   Multiwfn',color=TEAL,ha='right',size=13,weight='bold')
    fig.text(.047,.834,'A    局部特征与响应时间的秩相关',size=14,weight='bold')
    ax = fig.add_axes([.224,.174,.291,.61])
    ax.set_xlim(-.47, .56)
    ax.set_ylim(16.2, -.8)
    ax.axvline(0, color='#8aa0ae',lw=1.1)
    ax.set_xticks([-.4,-.2,0,.2,.4])
    ax.grid(axis='x',color=GRID,linewidth=.65)
    ax.tick_params(length=0,pad=9)
    ys = np.arange(len(s)) + (np.arange(len(s)) >= 12)*.45
    ax.set_yticks(ys, LABELS)
    ax.spines['left'].set_visible(False)
    for i, r in s.iterrows():
        col = TEAL if i < 12 else BLUE
        y = ys[i]
        ax.plot([r.ci_low, r.ci_high], [y,y],color=col,alpha=.77,lw=2,solid_capstyle='round')
        ax.scatter(r.rho,y,color=col,s=52,zorder=4,edgecolor='white',lw=.8)
        ax.text(.552,y,f'{r.rho:+.3f}',ha='right',va='center',size=10,color=col)
    ax.set_xlabel('Spearman ρ   /   点估计与 95% 置信区间',labelpad=12)
    fig.text(.60,.834,'B    加成碳的加权 $f^+$ 与文献响应时间',size=14,weight='bold')
    b = fig.add_axes([.661,.571,.284,.218])
    b.set_yscale('log')
    b.set_ylim(2.2,850)
    b.set_yticks([3,10,30,60,180,600], ['3','10','30','60','180','600'])
    b.set_xlim(.025,.21)
    b.grid(axis='y',color=GRID,linewidth=.65)
    b.axhline(60,ls='--',color=RUST,lw=1)
    b.scatter(m.ow_plus,m.time_s,s=35,c=TEAL,alpha=.8,edgecolors='white',lw=.55,zorder=3)
    b.set_xlabel('加成碳的加权 $f^+$')
    b.set_ylabel('响应时间（秒，对数轴）')
    b.text(.985,1.016,f"ρ = {s.rho.iloc[0]:.3f}",ha='right',va='bottom',transform=b.transAxes)
    fig.text(.60,.454,'C    同一条反应双键两端的加权 $f^+$',size=14,weight='bold')
    a = fig.add_axes([.661,.174,.284,.222])
    a.set_xlim(.015,.208)
    a.set_ylim(.015,.208)
    a.plot([.015,.208],[.015,.208],ls='--',color='#91a4ac',lw=1.2)
    a.scatter(c.ow_plus-c.cc_d_plus,c.ow_plus,c=np.where(c.cc_d_plus>0,BLUE,RUST),
              s=37,alpha=.86,edgecolors='white',lw=.55)
    for r in c[c.cc_d_plus<=0].itertuples():
        a.annotate('行 '+r.data_rows,(r.ow_plus-r.cc_d_plus,r.ow_plus),
                   xytext=(6,-4),textcoords='offset points',color=RUST,fontsize=10)
    a.set_xticks([.05,.10,.15,.20])
    a.set_yticks([.05,.10,.15,.20])
    a.set_xlabel('双键另一端的加权 $f^+$')
    a.set_ylabel('加成碳的加权 $f^+$')
    a.text(.98,.09,f'{(c.cc_d_plus>0).sum()} / {len(c)} 位于等值线上方',ha='right',
           transform=a.transAxes,color=BLUE,fontsize=10)
    fig.text(.047,.057,'绿色为全部 94 个分子，蓝色限 75 个 C=C 加成分子。区间为分子级自助法逐项估计。连续时间与快慢分组共 32 项检验，BH 校正后均未达 0.05。',size=10.4,color=MUTED)
    fig.savefig(HERE/'site_response.png',dpi=165)
    fig.savefig(HERE/'site_response.svg')
    plt.close(fig)


def atlas():
    mapping = pd.read_csv(HERE/'response_site_features.csv',dtype={'pre_sites_1based':str})
    ranks = pd.read_csv(HERE/'site_ranks.csv').set_index('data_row')
    top = pd.read_csv(HERE/'reactant_only.csv',dtype={'top_pre_1based':str}).set_index('data_row')
    cards = []
    for _, row in mapping.iterrows():
        mol = Chem.MolFromSmiles(row['Pre-binding SMILES'])
        i = int(row.data_row)
        rank = int(ranks.at[i,'rank_ow']) if i in ranks.index else None
        sites = [] if pd.isna(row.pre_sites_1based) else [int(s)-1 for s in row.pre_sites_1based.split('|')]
        predicted = [] if i not in top.index else [int(x)-1 for x in top.at[i,'top_pre_1based'].split('|')]
        colors = {}
        for atom in sorted(set(sites+predicted)):
            mol.GetAtomWithIdx(atom).SetProp('atomNote', str(atom+1))
            colors[atom] = ((.46,.86,.74) if atom in sites and atom in predicted else
                            (.99,.71,.45) if atom in sites else (.60,.78,.98))
        drawer = rdMolDraw2D.MolDraw2DSVG(680,390)
        drawer.drawOptions().padding = .105
        drawer.drawOptions().annotationFontScale = .8
        drawer.drawOptions().fillHighlights = True
        drawer.DrawMolecule(mol,highlightAtoms=list(colors),highlightBonds=[],highlightAtomColors=colors)
        drawer.FinishDrawing()
        svg = re.sub(r'^.*?<svg ', '<svg ', drawer.GetDrawingText(), flags=re.S)
        svg = re.sub(r"width='680px' height='390px'", '', svg)
        fields = ['ow_plus','ow_minus','ow_dual','local_omega_ev','adch_e','cm5_e','lumo','mayer_valence','cc_mayer']
        cards.append(dict(i=i, t=float(row.response_s), status=row.site_status, primary=bool(row.primary),
                          qc=row.graph_alignment, file=row.qc_file if row.qc_ok else '—',
                          sites=' / '.join(str(x+1) for x in sites) or '—',
                          best=' / '.join(str(x+1) for x in predicted) or '—',
                          rank=rank, n=int(top.at[i,'sp2_carbons']) if i in top.index else None,
                          vals=[None if pd.isna(row[f]) else round(row[f],5) for f in fields], svg=svg))
    template = (HERE/'atlas.template.html').read_text(encoding='utf8')
    (HERE/'site_atlas.html').write_text(template.replace('/*CARDS*/',json.dumps(cards,ensure_ascii=False,
                                        allow_nan=False).replace('</',r'<\/')),encoding='utf8')


if __name__ == '__main__':
    figure()
    atlas()
