#!/usr/bin/env python3
"""Figuras de resultados holdout, diretamente dos CSVs gerados."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--output",type=Path,default=ROOT/"results_tabicl")
p.add_argument("--model",default="TabICL")
args=p.parse_args()
d=pd.read_csv(args.output/"metrics_by_run.csv")
d=d[(d.protocol=="holdout") & (d.model==args.model)]
if d.empty:
    raise SystemExit(f"Sem resultados holdout do modelo {args.model}.")
scenarios=sorted(d.scenario.unique(),key=lambda x:int(x[1:]))
ref=pd.read_csv(ROOT/"menezes_table2.csv")
best=ref.sort_values(["R2","RMSE"],ascending=[False,True]).drop_duplicates("scenario").set_index("scenario")
dest=args.output/"figures"
dest.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True,layout="constrained")
for ax,metric,label in zip(axes,["R2","RMSE","MAE"],["R²","RMSE (m/h)","MAE (m/h)"]):
    ax.boxplot([d.loc[d.scenario==sc,metric].values for sc in scenarios],
       tick_labels=scenarios, showmeans=True, patch_artist=True,
       boxprops={"facecolor":"#c8e5ee","edgecolor":"#33667d"},
       medianprops={"color":"#164957","linewidth":1.6},
       meanprops={"marker":"o","markerfacecolor":"#007e87","markeredgecolor":"#007e87","markersize":4})
    x=[]; y=[]
    for i,sc in enumerate(scenarios,1):
        if sc in best.index: x.append(i); y.append(best.loc[sc,metric])
    if x: ax.scatter(x,y,marker="D",color="#b44b28",s=30,label="Menezes: modelo de maior R² publicado",zorder=4)
    ax.set_ylabel(label)
    ax.grid(axis="y",alpha=.2)
    if metric=="R2": ax.axhline(0,color="0.55",linestyle=":",linewidth=.8)
    ax.legend(loc="best",frameon=False,fontsize=9)
axes[0].set_title(f"{args.model} | Repetições holdout 70/30 por conjunto de preditores")
axes[-1].set_xlabel("Conjunto de preditores")
for fmt in ["png","pdf"]:
    fig.savefig(dest/f"holdout_{args.model}.{fmt}",dpi=300)
plt.close(fig)
print(dest)
