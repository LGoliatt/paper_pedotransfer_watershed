#!/usr/bin/env python3
"""
projeto_ksat - Framework AutoML para PTFs de Ksat com NSGA-II Robusto
Dataset: pw.csv (105 amostras subtropicais, Menezes Filho et al. 2026)
Execute: python main.py
Requisitos: requirements.txt
YEO-JOHNSON REMOVIDO + SEM Partial Dependence Plots
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_percentage_error as mape, mean_squared_error
from sklearn.feature_selection import RFE
from sklearn.base import clone
import warnings
warnings.filterwarnings("ignore")

# =========================
# Plot config (show on screen)
# =========================
def setup_matplotlib():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

def show_or_save(path=None, show=True):
    plt.tight_layout()
    if path is not None:
        plt.savefig(path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


# =========================
# ML extras
# =========================
try:
    from xgboost import XGBRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.ensemble import StackingRegressor
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    print("Instale extras: pip install xgboost shap")
    SHAP_AVAILABLE = False
    raise


# =========================
# NSGA-II pymoo (pymoo>=0.6 compatible)
# =========================
try:
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.optimize import minimize
    from pymoo.operators.sampling.rnd import BinaryRandomSampling
    from pymoo.operators.crossover.pntx import TwoPointCrossover
    from pymoo.operators.mutation.bitflip import BitflipMutation
    from pymoo.core.problem import ElementwiseProblem
    PYMOO_AVAILABLE = True
except ImportError:
    print("pymoo não instalado. Usando fallback (top-RFE).")
    PYMOO_AVAILABLE = False
    ElementwiseProblem = None


# =========================
# VIF (robusto e sem truncar em 10)
# =========================
def compute_vif(X):
    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        X = np.asarray(X, dtype=float)
        X = X + 1e-12 * np.random.randn(*X.shape)
        vif = [variance_inflation_factor(X, i) for i in range(X.shape[1])]
        vif = np.array(vif, dtype=float)
        vif[~np.isfinite(vif)] = 1e6
        return vif
    except Exception:
        return np.full(X.shape[1], 1e6, dtype=float)


# =========================
# Unit sanity check for Ksat (mm/h -> m/h)
# =========================
def fix_ksat_units(y_raw):
    y_raw = np.asarray(y_raw, dtype=float)
    y_max = np.nanmax(y_raw)
    # heurística: se max >> 10, geralmente está em mm/h; paper usa m/h até ~3.46
    if y_max > 20:
        return y_raw / 1000.0, "m/h (convertido de mm/h)"
    return y_raw, "m/h"


# =========================
# Feature selection (corr -> RFE -> NSGA) TREINO-ONLY
# =========================
def select_features_train_only(X_train_scaled, y_train, feature_names, SEED):
    """
    Executa seleção de features usando APENAS o treino (evita vazamento):
      1) filtro por correlação (Spearman) no treino
      2) RFE (RF) no treino
      3) NSGA-II no treino (opcional; fallback top-RFE)

    Retorna:
      idx_final (índices em relação a X_train_scaled),
      feat_final (nomes),
      res (pymoo result ou None),
      best_idx (índice do knee ou None)
    """

    # 1) correlação no treino
    corr_tr = pd.DataFrame(X_train_scaled, columns=feature_names).corrwith(
        pd.Series(y_train), method="spearman"
    ).sort_values(key=abs, ascending=False)

    filt_mask = (np.abs(corr_tr) > 0.2).values
    # fallback se filtro remove demais
    if filt_mask.sum() < 2:
        topk = np.argsort(-np.abs(corr_tr.values))[:min(6, len(feature_names))]
        tmp = np.zeros(len(feature_names), dtype=bool)
        tmp[topk] = True
        filt_mask = tmp

    feat_names_filt = corr_tr.index[filt_mask].tolist()
    X_filt = X_train_scaled[:, filt_mask]

    # 2) RFE no treino
    rf_base = RandomForestRegressor(
        n_estimators=200, random_state=SEED, min_samples_leaf=5,
        max_features="sqrt", n_jobs=-1
    )
    n_select = min(8, X_filt.shape[1])
    rfe = RFE(rf_base, n_features_to_select=n_select).fit(X_filt, y_train)
    rfe_mask = rfe.support_

    X_rfe = X_filt[:, rfe_mask]
    feat_names_rfe = [fn for fn, ok in zip(feat_names_filt, rfe_mask) if ok]

    # 3) NSGA-II no treino (se disponível)
    if PYMOO_AVAILABLE and X_rfe.shape[1] >= 2:

        class FeatureNSGAProblem(ElementwiseProblem):
            def __init__(self, X, y, rf_base):
                self.X = X
                self.y = y
                self.rf_base = rf_base
                super().__init__(n_var=X.shape[1], n_obj=2, n_constr=1, xl=0, xu=1)

            def _evaluate(self, x, out, *args, **kwargs):
                x = np.asarray(x)
                selected = np.where(x > 0.5)[0]
                n_sel = len(selected)

                # limites de cardinalidade
                if n_sel < 2 or n_sel > 6:
                    out["F"] = [1.0, 1e3]
                    out["G"] = [1.0]
                    return

                X_sel = self.X[:, selected]

                # restrição VIF (média <= 5)
                vif_vals = compute_vif(X_sel)
                g = float(np.mean(vif_vals) - 5.0)
                out["G"] = [g]
                if g > 0:
                    out["F"] = [1.0, 1e3]
                    return

                # robustez: bootstrap + CV (no treino)
                scores = []
                kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
                for _ in range(12):
                    boot = np.random.choice(len(self.y), size=len(self.y), replace=True)
                    cv_scores = cross_val_score(
                        clone(self.rf_base),
                        self.X[boot][:, selected],
                        self.y[boot],
                        cv=kf,
                        scoring="r2",
                        n_jobs=-1
                    )
                    scores.append(cv_scores.mean())

                r2_mean = float(np.mean(scores))
                r2_std = float(np.std(scores))
                out["F"] = [-r2_mean, n_sel + 3.0 * r2_std]

        problem = FeatureNSGAProblem(X_rfe, y_train, rf_base)
        algorithm = NSGA2(
            pop_size=30,
            sampling=BinaryRandomSampling(),
            crossover=TwoPointCrossover(prob=0.9),
            mutation=BitflipMutation(prob=0.05),
        )

        res = minimize(problem, algorithm, ("n_gen", 60), seed=SEED, verbose=False)

        # knee point: distância ao "ideal" no espaço normalizado
        F = np.asarray(res.F, dtype=float)
        F_norm = F / (np.max(F, axis=0) + 1e-8)
        ideal = np.array([np.min(F_norm[:, 0]), np.min(F_norm[:, 1])], dtype=float)
        dist = np.sqrt(np.sum((F_norm - ideal[None, :]) ** 2, axis=1))
        best_idx = int(np.argmin(dist))

        nsga_mask = (res.X[best_idx] > 0.5)
        feat_final = [nm for nm, ok in zip(feat_names_rfe, nsga_mask) if ok]

        # mapear índices até o X_train_scaled
        idx_corr = np.where(filt_mask)[0]                 # -> X_train_scaled
        idx_rfe = idx_corr[np.where(rfe_mask)[0]]         # -> X_train_scaled
        idx_final = idx_rfe[np.where(nsga_mask)[0]]       # -> X_train_scaled

        # fallback se por algum motivo ficar vazio
        if len(idx_final) == 0:
            idx_final = idx_rfe[:min(4, len(idx_rfe))]
            feat_final = [feature_names[i] for i in idx_final]
            res, best_idx = None, None

        return idx_final, feat_final, res, best_idx

    # fallback: top-RFE
    idx_corr = np.where(filt_mask)[0]
    idx_rfe = idx_corr[np.where(rfe_mask)[0]]
    idx_final = idx_rfe[:min(4, len(idx_rfe))]
    feat_final = [feature_names[i] for i in idx_final]
    return idx_final, feat_final, None, None


# =========================
# Config
# =========================
SEED = 42
np.random.seed(SEED)

OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)

setup_matplotlib()
SHOW_PLOTS = True  # True: mostra na tela; False: só salva


print("=== 01. Pré-processamento (SEM YeoJohnson) ===")
df = pd.read_csv("./data/pw.csv")
print("Dataset info:")
print(df.head())
print(f"Shape: {df.shape}")
print(df.columns.tolist())

X_raw = df.iloc[:, :-1].values
y_raw = df.iloc[:, -1].values

# corrigir unidade se necessário
y_raw_fixed, unit_label = fix_ksat_units(y_raw)
print(f"Unidade detectada para Ksat: {unit_label} | max={np.max(y_raw_fixed):.3f}")

# Outliers físicos (no papel, agora em m/h)
mask = (y_raw_fixed > 0) & (y_raw_fixed <= 3.46) & (np.all(X_raw >= 0, axis=1))
X = X_raw[mask]
y = y_raw_fixed[mask]
print(f"Após outliers: {len(y)} amostras ({100*len(y)/len(y_raw):.1f}%)")

# Transformação log1p
yt = np.log1p(y)

# nomes (x1..x12)
feature_names = [f"x{i+1}" for i in range(X.shape[1])]

# Features derivadas
sand_idx, clay_idx = 0, 2
mic_idx, mac_idx = 6, 7
pt_idx, fc_idx = 5, 8

estrutura = X[:, mac_idx] / (X[:, mac_idx] + X[:, mic_idx] + 1e-8)
textura_crit = np.sqrt(X[:, sand_idx] / (X[:, clay_idx] + 1e-8))
phi_noncap = X[:, mac_idx] - (X[:, pt_idx] - X[:, fc_idx])

X_eng = np.column_stack([X, estrutura, textura_crit, phi_noncap])
feature_names = feature_names + ["estrutura", "textura_crit", "phi_noncap"]

# OBS: scaling será feito DENTRO DO FOLD para evitar vazamento
# Aqui só salvamos um "clean" descritivo sem inferir seleção
df_eng_desc = pd.DataFrame(X_eng, columns=feature_names)
df_eng_desc["Ksat_log"] = yt
df_eng_desc["Ksat_orig_mh"] = y
df_eng_desc.to_csv(OUT_DIR / "data_clean_raw_eng.csv", index=False)


print("=== 02. EDA (descritivo, não usado para seleção) ===")
# correlação descritiva com base em scaling global só para EDA (não para seleção)
scaler_tmp = RobustScaler().fit(X_eng)
X_scaled_tmp = scaler_tmp.transform(X_eng)
corr_desc = pd.DataFrame(X_scaled_tmp, columns=feature_names).corrwith(
    pd.Series(yt), method="spearman"
).sort_values(key=abs, ascending=False)
print("Top correlações (DESCRITIVO) com Ksat_log:")
print(corr_desc.head(10))

# heatmap (descritivo)
corr_mat = pd.DataFrame(X_scaled_tmp, columns=feature_names).corr()
plt.figure(figsize=(11, 9))
ax = sns.heatmap(corr_mat, cmap="coolwarm", center=0, linewidths=0.2, linecolor="white",
                 cbar_kws={"shrink": 0.8})
ax.set_title("Matriz de correlação (descritivo)")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
show_or_save(OUT_DIR / "corr_matrix.png", show=SHOW_PLOTS)


print("=== 03. Outer CV leakage-free (scaling + seleção dentro do fold) ===")
outer_kf = KFold(10, shuffle=True, random_state=SEED)
r2_scores = {"RF": [], "XGB": [], "Stack": []}

selected_by_fold = []
pareto_saved_once = False

for fold, (train_idx, val_idx) in enumerate(outer_kf.split(X_eng), start=1):
    X_tr_raw, X_vl_raw = X_eng[train_idx], X_eng[val_idx]
    y_tr, y_vl = yt[train_idx], yt[val_idx]

    # scaling FIT APENAS no treino
    scaler = RobustScaler().fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw)
    X_vl = scaler.transform(X_vl_raw)

    # seleção APENAS no treino
    idx_final, feat_final, res_fold, best_idx_fold = select_features_train_only(
        X_tr, y_tr, feature_names, SEED
    )
    selected_by_fold.append(feat_final)

    X_tr_f = X_tr[:, idx_final]
    X_vl_f = X_vl[:, idx_final]

    # modelos (novos por fold)
    rf_opt = RandomForestRegressor(
        n_estimators=50, max_features="sqrt", min_samples_leaf=5,
        random_state=SEED, n_jobs=-1
    )
    xgb_opt = XGBRegressor(
        n_estimators=50, reg_alpha=1, reg_lambda=10,
        random_state=SEED, n_jobs=-1, objective="reg:squarederror"
    )
    svr_opt = SVR(kernel="rbf")

    # RF
    rf_opt.fit(X_tr_f, y_tr)
    r2_scores["RF"].append(r2_score(y_vl, rf_opt.predict(X_vl_f)))

    # XGB
    xgb_opt.fit(X_tr_f, y_tr)
    r2_scores["XGB"].append(r2_score(y_vl, xgb_opt.predict(X_vl_f)))

    # Stack
    stack = StackingRegressor(
        estimators=[("rf", clone(rf_opt)), ("xgb", clone(xgb_opt)), ("svr", clone(svr_opt))],
        final_estimator=RidgeCV(),
        n_jobs=-1
    )
    stack.fit(X_tr_f, y_tr)
    r2_scores["Stack"].append(r2_score(y_vl, stack.predict(X_vl_f)))

    print(f"[fold {fold:02d}] nfeat={len(feat_final)} | R²(Stack)={r2_scores['Stack'][-1]:.3f} | feats={feat_final}")

    # (opcional) salvar/mostrar um Pareto apenas uma vez (primeiro fold) para não poluir
    if PYMOO_AVAILABLE and (res_fold is not None) and (not pareto_saved_once):
        F = np.asarray(res_fold.F)
        plt.figure(figsize=(7.5, 5.5))
        plt.scatter(-F[:, 0], F[:, 1], alpha=0.65, s=35)
        plt.scatter(-F[best_idx_fold, 0], F[best_idx_fold, 1], s=140, marker="X", label="Knee-point")
        plt.xlabel("R² (CV, bootstrap médio)")
        plt.ylabel("#Features + 3×σ(R²)")
        plt.title("NSGA-II Pareto Front (treino-only; fold 1)")
        plt.legend(loc="best")
        show_or_save(OUT_DIR / "nsga_pareto.png", show=SHOW_PLOTS)
        pareto_saved_once = True

print("\nR² Outer-CV leakage-free (comparável ao paper 0.76):")
for model, scores in r2_scores.items():
    print(f"  {model}: {np.mean(scores):.3f} ± {np.std(scores):.3f}")


print("=== 04. Fit final (DESCRITIVO) para SHAP/figuras ===")
# Para figuras/SHAP, fazemos um fit em todo o dataset (descritivo).
# Importante: não usar este fit como validação (a validação é o outer-CV acima).
scaler_final = RobustScaler().fit(X_eng)
X_scaled_full = scaler_final.transform(X_eng)

idx_final_full, feat_final_full, res_full, best_idx_full = select_features_train_only(
    X_scaled_full, yt, feature_names, SEED
)
X_final = X_scaled_full[:, idx_final_full]
features_otimas = feat_final_full
print(f"Features finais (fit descritivo): {features_otimas}")

rf_final = RandomForestRegressor(
    n_estimators=250, max_features="sqrt", min_samples_leaf=5,
    random_state=SEED, n_jobs=-1
).fit(X_final, yt)

y_pred_log = rf_final.predict(X_final)
r2_log_fit = r2_score(yt, y_pred_log)

y_pred = np.expm1(y_pred_log)
nse = 1 - mean_squared_error(y, y_pred) / np.var(y)

# KGE correto (forma clássica)
r = np.corrcoef(y, y_pred)[0, 1] if len(y) > 2 else 0.0
alpha = (np.std(y_pred, ddof=1) / np.std(y, ddof=1)) if np.std(y, ddof=1) > 0 else 0.0
beta = (np.mean(y_pred) / np.mean(y)) if np.mean(y) != 0 else 0.0
kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)

results = {
    "unit": unit_label,
    "features_otimas": features_otimas,
    "n_features": len(features_otimas),
    "outer_cv_r2": {k: [float(v) for v in vals] for k, vals in r2_scores.items()},
    "outer_cv_r2_mean_sd": {k: [float(np.mean(vals)), float(np.std(vals))] for k, vals in r2_scores.items()},
    "descriptive_fit": {
        "r2_log_fit": float(r2_log_fit),
        "r2_orig_fit": float(r2_score(y, y_pred)),
        "nse_fit": float(nse),
        "kge_fit": float(kge),
        "mape_fit": float(mape(y, y_pred))
    },
    "paper_baseline_r2": 0.76,
    "pymoo_available": bool(PYMOO_AVAILABLE),
}

with open(OUT_DIR / "results.json", "w") as f:
    json.dump(results, f, indent=2)


print("=== 05. SHAP (apenas; descritivo) ===")
if SHAP_AVAILABLE:
    explainer = shap.TreeExplainer(rf_final)
    n_sub = min(100, X_final.shape[0])
    shap_values = explainer.shap_values(X_final[:n_sub])
    shap.summary_plot(shap_values, X_final[:n_sub], feature_names=features_otimas, show=False, max_display=10)
    show_or_save(OUT_DIR / "shap_summary.png", show=SHOW_PLOTS)


print("=== 06. Figura final (melhorada) + em tela ===")
fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=120)

# 1) Observed vs Predicted
ax = axes[0, 0]
ax.scatter(y, y_pred, alpha=0.7, s=35)
mn = float(min(np.min(y), np.min(y_pred)))
mx = float(max(np.max(y), np.max(y_pred)))
ax.plot([mn, mx], [mn, mx], "r--", lw=2)
ax.set_xlim(mn, mx)
ax.set_ylim(mn, mx)
ax.set_xlabel("Ksat Observed (m/h)")
ax.set_ylabel("Ksat Predicted (m/h)")
ax.set_title(f"Fit descritivo | R²={r2_score(y,y_pred):.3f} | NSE={nse:.3f}")

# 2) Pareto front (se disponível; descritivo)
ax = axes[0, 1]
if PYMOO_AVAILABLE and (res_full is not None):
    F = np.asarray(res_full.F)
    ax.scatter(-F[:, 0], F[:, 1], alpha=0.65, s=30)
    ax.scatter(-F[best_idx_full, 0], F[best_idx_full, 1], s=140, marker="X")
    ax.set_xlabel("R² CV")
    ax.set_ylabel("#Feats + VarPenalty")
    ax.set_title("NSGA-II Pareto (descritivo)")
else:
    ax.text(0.5, 0.5, "NSGA-II não disponível", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Feature Selection")

# 3) Feature importance
ax = axes[1, 0]
importances = rf_final.feature_importances_
order = np.argsort(importances)
ax.barh(np.array(features_otimas)[order], importances[order])
ax.set_xlabel("Importância (RF)")
ax.set_title("Feature Importance (RF)")

# 4) Residuals
ax = axes[1, 1]
residuals = y - y_pred
ax.scatter(y_pred, residuals, alpha=0.6, s=30)
ax.axhline(0, color="r", linestyle="--", lw=1.8)
ax.set_xlabel("Predicted (m/h)")
ax.set_ylabel("Residual (m/h)")
ax.set_title("Residuals vs Predicted")

for ax in axes.ravel():
    ax.grid(True, alpha=0.25, linestyle="--")

plt.tight_layout()
plt.savefig(OUT_DIR / "final_results.tiff", format="tiff", dpi=600, bbox_inches="tight")
plt.savefig(OUT_DIR / "final_results.png", dpi=300, bbox_inches="tight")
if SHOW_PLOTS:
    plt.show()
plt.close()


print("\n✅ PIPELINE COMPLETO (leakage-free no CV)! Results em:", OUT_DIR)
print("Outer-CV (leakage-free) R²:")
for model, scores in r2_scores.items():
    print(f"  {model}: {np.mean(scores):.3f} ± {np.std(scores):.3f}")
print(f"Fit descritivo (não usar como validação): R²log={r2_log_fit:.3f} | R²orig={r2_score(y,y_pred):.3f}")
print("\nArquivos gerados:")
print("- results.json (CV leakage-free + fit descritivo)")
print("- data_clean_raw_eng.csv (engenharia de atributos, sem scaling/seleção)")
print("- corr_matrix.png")
print("- nsga_pareto.png (se pymoo disponível; fold 1)")
print("- shap_summary.png")
print("- final_results.tiff / final_results.png")
