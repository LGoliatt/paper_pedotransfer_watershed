#!/usr/bin/env python3
"""Benchmark local TabICLv2 para Ksat (Sanga Ellert).
Dados: Soares et al. (2025), DOI 10.17632/hzjsp2yncy.2, CC BY 4.0.
Cenários M1–M12: Menezes Filho et al. (2026), DOI 10.1007/s12665-026-12835-2.
M13: todas as 11 covariáveis físico-hídricas. Não utiliza API de IA.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
CHECKPOINT = "tabicl-regressor-v2-20260212.ckpt"
SCHEMA_VERSION = 1
SETS = {
    "M1": ["mac"],
    "M2": ["φe"],
    "M3": ["Sand"],
    "M4": ["Sand", "Clay", "Silt"],
    "M5": ["Sand", "Ds", "OC"],
    "M6": ["Clay", "Ds", "OC"],
    "M7": ["Sand", "Clay", "Silt", "Ds", "OC"],
    "M8": ["Sand", "Clay", "Ds", "φe"],
    "M9": ["Sand", "Clay", "Ds", "mac"],
    "M10": ["Sand", "Clay", "Silt", "Ds", "mac"],
    "M11": ["Sand", "Clay", "Silt", "Ds", "φe"],
    "M12": ["Sand", "Clay", "Silt", "Ds", "mac", "OC"],
    "M13": ["Sand", "Silt", "Clay", "OC", "Ds", "PT", "mic", "mac", "ƟCC", "φe", "ƟPMP"],
}
MODELS = ["TabICL", "LR", "RF", "DT", "SVR", "ANN", "Dummy"]

def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=str), encoding="utf-8")
    tmp.replace(path)

def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(path)

def packages():
    output = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("tabicl", "torch", "scikit-learn", "numpy", "pandas", "scipy"):
        try:
            output[name] = md.version(name)
        except md.PackageNotFoundError:
            output[name] = None
    return output

def parse_list(raw, choices, name):
    entries = [x.strip() for x in raw.split(",") if x.strip()]
    if not entries or len(set(entries)) != len(entries) or not set(entries).issubset(choices):
        raise ValueError(f"{name}: selecione elementos únicos de {list(choices)}.")
    return entries

def load_data(path: Path):
    d = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    d.columns = d.columns.str.strip()
    if "CO" in d and "OC" not in d:
        d = d.rename(columns={"CO": "OC"})
    if "CO" in d and "OC" in d:
        raise ValueError("Arquivo contém simultaneamente CO e OC; confirme a origem.")
    need = ["Obs", "Ksat", *SETS["M13"]]
    missing = sorted(set(need) - set(d.columns))
    if missing:
        raise ValueError(f"Colunas ausentes: {missing}")
    d = d[need].copy()
    for col in need:
        d[col] = pd.to_numeric(d[col], errors="raise")
    if d.isna().any().any() or not np.isfinite(d.to_numpy()).all():
        raise ValueError("Base tem dados faltantes/não finitos. Não omitir linhas automaticamente.")
    if len(d) != 105 or d.Obs.duplicated().any() or set(d.Obs) != set(range(1, 106)):
        raise ValueError("Este benchmark exige as 105 observações Ellert (IDs 1..105, únicos).")
    # Preserva estritamente a ordem original: random_state atua sobre os índices.
    if d.Obs.astype(int).tolist() != list(range(1, 106)):
        raise ValueError("Ordem de Obs alterada; use CSV original (Obs 1..105) para reproduzir o holdout.")
    d["Obs"] = d.Obs.astype(int)
    if not d.Ksat.between(0.0, 10.0, inclusive="right").all():
        raise ValueError("Ksat inválido para a base Ellert (m/h). Verifique perda de casas decimais no CSV do GitHub.")
    if not (abs(d[["Sand","Silt","Clay"]].sum(axis=1)-100.0) <= 0.05).all():
        raise ValueError("Areia+silte+argila incompatíveis com 100%. Use a base original.")
    if not d.PT.between(0, 1).all() or not d.mac.between(0,100).all() or not d.mic.between(0,100).all():
        raise ValueError("Porosidades em escala incorreta. Use o CSV original.")
    if not (abs(d.PT - (d.mac+d.mic)/100) <= .002).all():
        raise ValueError("PT incompatível com micro+macroporosidade. Verifique a base.")
    if not (abs(d["φe"] - (d.PT-d["ƟCC"])) <= .002).all():
        raise ValueError("Porosidade efetiva incompatível com PT−CC. Verifique a base.")
    if (d["φe"] < 0).any():
        print("AVISO: φe negativa em Obs", d.loc[d["φe"] < 0, "Obs"].tolist(),
              "(valor original preservado; não excluir retrospectivamente).", flush=True)
    return d

def get_splits(d, args, seeds):
    ix = np.arange(len(d))
    plans = []
    if args.protocol in ("holdout", "both"):
        for seed in seeds:
            tr, te = train_test_split(ix, test_size=.30, random_state=seed, shuffle=True)
            plans.append(("holdout", f"seed{seed}", seed, tr, te, None))
    if args.protocol in ("spatial", "both"):
        if args.spatial_groups is None:
            raise ValueError("--spatial-groups é obrigatório para os protocolos espacial/both.")
        g = pd.read_csv(args.spatial_groups, sep=None, engine="python", encoding="utf-8-sig")
        if not {"Obs", "block"}.issubset(g.columns) or g.Obs.duplicated().any() or g.block.isna().any():
            raise ValueError("CSV espacial deve ter Obs e block, IDs únicos, sem grupos nulos.")
        if set(g.Obs) != set(d.Obs):
            raise ValueError("O CSV espacial deve conter todos os 105 IDs.")
        groups = g.set_index("Obs").loc[d.Obs, "block"].astype(str).to_numpy()
        if len(np.unique(groups)) != 5:
            raise ValueError("O protocolo espacial requer exatamente cinco blocos confirmados.")
        for i, (tr, te) in enumerate(GroupKFold(n_splits=5).split(ix, groups=groups)):
            plans.append(("spatial", f"fold{i}", None, tr, te, groups))
    for _, label, _, tr, te, groups in plans:
        assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == len(d), label
        if groups is not None:
            assert not set(groups[tr]) & set(groups[te]), label
    return plans

def create_tabicl(args):
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    from tabicl import TabICLRegressor
    opts = dict(
        device=None if args.device == "auto" else args.device,
        n_estimators=args.ensemble, random_state=args.model_seed,
        n_jobs=args.threads, batch_size=args.batch_size,
        checkpoint_version=CHECKPOINT, allow_auto_download=not args.offline,
        verbose=False,
    )
    if args.checkpoint:
        opts["model_path"] = str(args.checkpoint.resolve())
    return TabICLRegressor(**opts)

def baseline(name, args):
    s = args.model_seed
    if name == "LR":
        return LinearRegression(), {}
    if name == "Dummy":
        return DummyRegressor(strategy="mean"), {}
    if name == "RF":
        return RandomForestRegressor(n_estimators=100, random_state=s, n_jobs=1), {
            "min_samples_leaf":[1,3,5], "max_features":[0.5,1.0], "max_depth":[None,5]}
    if name == "DT":
        return DecisionTreeRegressor(random_state=s), {
            "max_depth":[2,4,6,None], "min_samples_leaf":[1,3,5]}
    if name == "SVR":
        return make_pipeline(StandardScaler(), SVR(kernel="rbf")), {
            "svr__C":[0.1,1.0,10.0], "svr__epsilon":[0.05,0.1,0.2], "svr__gamma":["scale","auto"]}
    if name == "ANN":
        estimator = TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), MLPRegressor(
                hidden_layer_sizes=(8,), solver="lbfgs", alpha=0.01,
                random_state=s, max_iter=1000)),
            transformer=StandardScaler())
        return estimator, {
            "regressor__mlpregressor__hidden_layer_sizes":[(8,), (16,), (8,8)],
            "regressor__mlpregressor__alpha":[0.001,0.01,0.1]}
    raise ValueError(name)

def fit_predict(name, Xtr, Xte, ytr, inner_groups, args):
    if name == "TabICL":
        model = create_tabicl(args)
    else:
        model, grid = baseline(name, args)
        if args.baseline_mode == "tuned" and grid:
            if inner_groups is None:
                cv = KFold(n_splits=5, shuffle=True, random_state=args.model_seed)
            else:
                cv = GroupKFold(n_splits=len(np.unique(inner_groups)))
            model = GridSearchCV(
                model, grid, cv=cv, scoring="neg_root_mean_squared_error",
                refit=True, n_jobs=args.baseline_jobs, error_score="raise"
            )
    before = time.perf_counter()
    if isinstance(model, GridSearchCV) and inner_groups is not None:
        model.fit(Xtr, ytr, groups=inner_groups)
    else:
        model.fit(Xtr, ytr)
    fit_s = time.perf_counter() - before
    before = time.perf_counter()
    p = np.asarray(model.predict(Xte), dtype=float).reshape(-1)
    pred_s = time.perf_counter() - before
    if not np.isfinite(p).all():
        raise ValueError(f"{name} produziu predições não finitas.")
    return p, fit_s, pred_s, getattr(model, "best_params_", {}), (
        float(-model.best_score_) if isinstance(model, GridSearchCV) else None)

def metrics(y, p):
    err = p-y
    return dict(R2=float(r2_score(y,p)), RMSE=float(np.sqrt(mean_squared_error(y,p))),
                MAE=float(mean_absolute_error(y,p)), Bias=float(err.mean()),
                Negative=int(np.sum(p<0)))

def export(output: Path, reference: Path):
    files = sorted((output/"runs").glob("*.json"))
    if not files:
        print("Nenhum resultado concluído para exportar.", flush=True); return
    runs, preds = [], []
    for f in files:
        obj = json.loads(f.read_text(encoding="utf-8"))
        head = obj["metadata"]
        runs.append({**head, **obj["metrics"], "best_params":json.dumps(obj["best_params"],ensure_ascii=False,default=str)})
        for obs, y, p in zip(obj["test_ids"], obj["observed"], obj["predicted"], strict=True):
            preds.append({k:head[k] for k in ("protocol","split","seed","scenario","model")} |
                         {"Obs":obs, "observed":y, "predicted":p, "residual":p-y})
    a = pd.DataFrame(runs)
    b = pd.DataFrame(preds)
    a["scenario_no"] = a.scenario.str[1:].astype(int)
    a = a.sort_values(["protocol","scenario_no","model","seed","split"]).drop(columns="scenario_no")
    atomic_csv(a, output/"metrics_by_run.csv")
    atomic_csv(b, output/"predictions.csv")

    # Holdout: distribuição sobre splits, não média de folds nem IC de observações independentes.
    h = a[a.protocol=="holdout"]
    if len(h):
        rows = []
        for (sc, model), g in h.groupby(["scenario","model"]):
            row = {"scenario":sc,"model":model,"n_runs":len(g)}
            for metric in ["R2","RMSE","MAE","Bias","Negative","fit_seconds","predict_seconds"]:
                v=g[metric]; row.update({metric+"_mean":v.mean(),metric+"_std":v.std(),
                    metric+"_median":v.median(),metric+"_min":v.min(),metric+"_max":v.max(),
                    metric+"_p05":v.quantile(.05),metric+"_p95":v.quantile(.95)})
            rows.append(row)
        summ = pd.DataFrame(rows)
        summ = summ.assign(_n=summ.scenario.str[1:].astype(int)).sort_values(["_n","model"]).drop(columns="_n")
        atomic_csv(summ, output/"summary_holdout.csv")
        # Paired differences on the same split, same scenario, no independent-split p-values.
        tab = h[h.model=="TabICL"]
        other = h[h.model!="TabICL"]
        if len(tab) and len(other):
            pair = tab.merge(other, on=["scenario","split","seed","protocol"], suffixes=("_TabICL","_baseline"))
            pair = pair[["scenario","split","seed","model_baseline","RMSE_TabICL","RMSE_baseline",
                        "MAE_TabICL","MAE_baseline","R2_TabICL","R2_baseline"]].copy()
            pair["delta_RMSE_baseline_minus_TabICL"] = pair.RMSE_baseline-pair.RMSE_TabICL
            pair["delta_MAE_baseline_minus_TabICL"] = pair.MAE_baseline-pair.MAE_TabICL
            pair["delta_R2_TabICL_minus_baseline"] = pair.R2_TabICL-pair.R2_baseline
            atomic_csv(pair, output/"paired_comparisons.csv")
            psummary=[]
            for (sc, model), g in pair.groupby(["scenario","model_baseline"]):
                r={"scenario":sc,"baseline":model,"n_pairs":len(g)}
                for col in ["delta_RMSE_baseline_minus_TabICL","delta_MAE_baseline_minus_TabICL","delta_R2_TabICL_minus_baseline"]:
                    r[col+"_mean"]=g[col].mean()
                    r[col+"_median"]=g[col].median()
                    r[col+"_win_fraction"]=float((g[col]>0).mean())
                psummary.append(r)
            atomic_csv(pd.DataFrame(psummary),output/"paired_summary.csv")
        if reference.exists() and len(tab):
            ref = pd.read_csv(reference)
            # Compare published numbers descriptively: benchmark split not officially confirmed.
            best = ref.sort_values(["R2","RMSE"],ascending=[False,True]).drop_duplicates("scenario")
            best=best.rename(columns={"R2":"published_best_R2","RMSE":"published_RMSE_of_R2_best","MAE":"published_MAE_of_R2_best"})
            comp=summ[summ.model=="TabICL"].merge(best,on="scenario",how="left")
            seed0=tab[tab.seed==0][["scenario","R2","RMSE","MAE"]].rename(columns={k:k+"_seed0" for k in ["R2","RMSE","MAE"]})
            comp=comp.merge(seed0,on="scenario",how="left")
            comp["delta_seed0_R2_vs_published"]=comp.R2_seed0-comp.published_best_R2
            columns=["scenario","published_model","published_best_R2","published_RMSE_of_R2_best","published_MAE_of_R2_best",
                     "R2_seed0","RMSE_seed0","MAE_seed0","delta_seed0_R2_vs_published",
                     "n_runs","R2_mean","R2_std","RMSE_mean","MAE_mean"]
            atomic_csv(comp[columns],output/"comparison_menezes.csv")
    spatial=b[b.protocol=="spatial"]
    if len(spatial):
        rows=[]
        for (sc, model), g in spatial.groupby(["scenario","model"]):
            ids=g.Obs
            complete=(len(g)==105 and ids.nunique()==105)
            row={"scenario":sc,"model":model,"n_predictions":len(g),"complete":complete}
            if complete:
                row.update(metrics(g.observed.to_numpy(),g.predicted.to_numpy()))
            rows.append(row)
        atomic_csv(pd.DataFrame(rows),output/"spatial_oof_summary.csv")
    print(f"Exportados {len(runs)} experimentos e {len(preds)} predições para {output}",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data",type=Path,default=ROOT/"original_ellert.csv")
    p.add_argument("--output",type=Path,default=ROOT/"results_tabicl")
    p.add_argument("--seeds",default=",".join(map(str,range(20))),help="Sementes de divisão 70/30, separadas por vírgula.")
    p.add_argument("--scenarios",default=",".join(SETS),help="Cenários separados por vírgula.")
    p.add_argument("--models",default="TabICL",help="Modelos: "+",".join(MODELS))
    p.add_argument("--baselines",action="store_true",help="Inclui LR, RF, DT, SVR, ANN, Dummy nos mesmos splits.")
    p.add_argument("--baseline-mode",choices=["fixed","tuned"],default="tuned",help="Tuning por CV interna apenas no treino.")
    p.add_argument("--baseline-jobs",type=int,default=1)
    p.add_argument("--model-seed",type=int,default=42,help="Semente FIXA do modelo; só varia a divisão.")
    p.add_argument("--ensemble",type=int,default=8)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--device",default="cpu",help="cpu, cuda, cuda:0 ou auto.")
    p.add_argument("--checkpoint",type=Path,help="Checkpoint oficial em caminho local (opcional).")
    p.add_argument("--offline",action="store_true",help="Sem download: exige checkpoint/cache local.")
    p.add_argument("--protocol",choices=["holdout","spatial","both"],default="holdout")
    p.add_argument("--spatial-groups",type=Path,help="CSV com Obs e block (5 blocos confirmados).")
    p.add_argument("--dry-run",action="store_true",help="Valida a base e imprime o plano sem treinar.")
    p.add_argument("--summary-only",action="store_true",help="Só reexporta os JSONs existentes.")
    p.add_argument("--continue-on-error",action="store_true",help="Registra erro e prossegue; rerun tenta falhas.")
    args=p.parse_args()
    reference=ROOT/"menezes_table2.csv"
    if args.summary_only:
        export(args.output, reference); return 0
    if min(args.ensemble,args.batch_size,args.threads)<1 or args.baseline_jobs==0:
        p.error("ensemble, batch-size e threads devem ser positivos; baseline-jobs não pode ser zero.")
    seeds=[int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds or len(set(seeds))!=len(seeds) or any(s<0 or s>=2**32 for s in seeds):
        p.error("Sementes devem ser únicas e entre 0 e 2**32-1.")
    scenarios=parse_list(args.scenarios,SETS,"--scenarios")
    models=parse_list(args.models,MODELS,"--models")
    if args.baselines:
        models=list(dict.fromkeys([*models,*MODELS[1:]]))
    if args.checkpoint and not args.checkpoint.is_file():
        p.error("Arquivo de checkpoint não encontrado.")
    d=load_data(args.data)
    splits=get_splits(d,args,seeds)
    n_tasks=len(splits)*len(scenarios)*len(models)
    print(f"Plano: {len(d)} amostras, {len(splits)} divisões, {len(scenarios)} cenários, {len(models)} modelos = {n_tasks} experimentos",flush=True)
    print("Cenários:",", ".join(scenarios),"; Modelos:",", ".join(models),flush=True)
    print("Tamanhos dos splits:",[(label,len(tr),len(te)) for _,label,_,tr,te,_ in splits],flush=True)
    if args.dry_run:
        return 0
    if "TabICL" in models:
        # Import/constructor check only; network access occurs on first fit.
        if args.offline: os.environ["HF_HUB_OFFLINE"]="1"
        create_tabicl(args)
    # Manifest prevents mixing configurations/results in an existing directory.
    manifest={
        "schema":SCHEMA_VERSION,"script_sha256":sha256(Path(__file__)),
        "data_sha256":sha256(args.data),"data_source":"10.17632/hzjsp2yncy.2",
        "reference":"10.1007/s12665-026-12835-2","test_size":.30,
        "seeds":seeds,"scenarios":{s:SETS[s] for s in scenarios},"models":models,
        "model_seed":args.model_seed,"ensemble":args.ensemble,"batch_size":args.batch_size,
        "device":args.device,"threads":args.threads,
        "checkpoint":CHECKPOINT,"checkpoint_sha256":sha256(args.checkpoint) if args.checkpoint else None,
        "baseline_mode":args.baseline_mode,"baseline_jobs":args.baseline_jobs,
        "protocol":args.protocol,"spatial_groups_sha256":sha256(args.spatial_groups) if args.spatial_groups else None,
        "versions":packages(),"planned_experiments":n_tasks,
    }
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    path=output/"manifest.json"
    if path.exists():
        previous=json.loads(path.read_text(encoding="utf-8"))
        if previous!=manifest:
            raise ValueError("Configuração/versões diferentes do manifesto existente. Use outra --output; não misture experimentos.")
    else:
        if (output/"runs").exists() and list((output/"runs").glob("*.json")):
            raise ValueError("Diretório contém resultados sem manifesto: use outra --output.")
        atomic_json(path,manifest)
    split_records=[]
    for protocol,label,seed,tr,te,_ in splits:
        split_records.extend({"protocol":protocol,"split":label,"seed":seed,"Obs":int(d.Obs.iloc[i]),"subset":subset}
                             for subset,indices in [("train",tr),("test",te)] for i in indices)
    atomic_csv(pd.DataFrame(split_records),output/"splits.csv")
    y=d.Ksat.to_numpy()
    done=0; failures=0
    try:
        for protocol,label,seed,tr,te,groups in splits:
            for sc in scenarios:
                cols=SETS[sc]; X=d[cols].to_numpy(dtype=float)
                for name in models:
                    dest=output/"runs"/f"{protocol}_{label}_{sc}_{name}.json"
                    if dest.exists():
                        done+=1; continue
                    try:
                        pred,fit_s,pred_s,best,cv_rmse=fit_predict(name,X[tr],X[te],y[tr],None if groups is None else groups[tr],args)
                        if len(pred)!=len(te):
                            raise ValueError("Número de predições diferente do tamanho do teste.")
                        results=metrics(y[te],pred)
                        obj={"metadata":{"protocol":protocol,"split":label,"seed":seed,"scenario":sc,"model":name,
                                 "features":"+".join(cols),"n_features":len(cols),"n_train":len(tr),"n_test":len(te),
                                 "model_seed":args.model_seed,"fit_seconds":fit_s,"predict_seconds":pred_s,
                                 "inner_CV_RMSE":cv_rmse},
                             "metrics":results,"best_params":best,"train_ids":d.Obs.iloc[tr].tolist(),
                             "test_ids":d.Obs.iloc[te].tolist(),"observed":y[te].tolist(),"predicted":pred.tolist()}
                        atomic_json(dest,obj)
                        done+=1
                        print(f"[{done}/{n_tasks}] {protocol}/{label}/{sc}/{name} R²={results['R2']:.4f} RMSE={results['RMSE']:.4f} MAE={results['MAE']:.4f}",flush=True)
                    except Exception as exc:
                        failures+=1
                        atomic_json(output/"errors"/dest.name,{"error":repr(exc),"traceback":traceback.format_exc()})
                        print(f"ERRO {dest.name}: {exc}",file=sys.stderr,flush=True)
                        if not args.continue_on_error:
                            raise
            export(output,reference)  # atualiza agregados ao fim de cada divisão
    finally:
        export(output,reference)
    print(f"Concluídos {done}/{n_tasks}; falhas nesta execução: {failures}.",flush=True)
    return int(done!=n_tasks)

if __name__=="__main__":
    raise SystemExit(main())
