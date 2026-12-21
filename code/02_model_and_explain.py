import sys
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from statsmodels.stats.multitest import multipletests
import shap

warnings.filterwarnings("ignore")
ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
N_REPEATS = 30
N_FOLDS = 5
SEED = 2026


feat = pd.read_csv(f"{ROOT}/data/radiomic_features.csv")
clin = pd.read_csv(f"{ROOT}/data/clinical_genomic.csv")
mol = pd.read_csv(f"{ROOT}/data/molecular_labels.csv")
df = clin.merge(feat, on="Patient").merge(mol, on="Patient", how="left")
RAD = [c for c in feat.columns if c.split("_")[0] in
       ("shape", "loc", "pre", "flair", "post", "enh")] + ["has_pre", "has_post"]
CLIN = ["age_at_initial_pathologic", "gender"]


def prune(cols, thr=0.90):
    X = df[cols]
    rho = X.corr(method="spearman").abs()
    order = sorted(cols, key=lambda c: (X[c].isna().sum(), cols.index(c)))
    keep = []
    for c in order:
        if all(rho.loc[c, k] <= thr or np.isnan(rho.loc[c, k]) for k in keep):
            keep.append(c)
    return [c for c in cols if c in keep]

RAD_PRUNED = prune(RAD)


def task_labels(name):
    if name == "IDHwt":
        s = df["IDH_STATUS"]; y = (s == "WT").astype(float); y[s.isna()] = np.nan
    elif name == "Codel":
        s = df["IDH_CODEL_SUBTYPE"]; y = pd.Series(np.nan, index=df.index)
        y[s == "IDHmut-codel"] = 1; y[s == "IDHmut-non-codel"] = 0
    elif name == "RNA_R2":
        s = df["RNASeqCluster"]; y = (s == 2).astype(float); y[s.isna()] = np.nan
    elif name == "Grade3":
        s = df["neoplasm_histologic_grade"]; y = (s == 2).astype(float); y[s.isna()] = np.nan
    elif name == "OSC3_proxy":
        s = df["OncosignCluster"]; y = (s == 3).astype(float); y[s.isna()] = np.nan
    return y

TASKS = ["IDHwt", "Codel", "RNA_R2", "Grade3", "OSC3_proxy"]

def make_model(kind):
    pre = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    if kind == "LR":
        clf = LogisticRegression(C=0.1, penalty="l2", class_weight="balanced", max_iter=5000)
    else:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                     class_weight="balanced_subsample", n_jobs=2, random_state=SEED)
    return Pipeline(pre + [("clf", clf)])

CONFIGS = [
    ("Clinical-LR", CLIN, "LR"),
    ("Radiomics-LR", RAD, "LR"),
    ("Radiomics-RF", RAD, "RF"),
    ("Radiomics+Age-LR", RAD + ["age_at_initial_pathologic"], "LR"),
    ("Radiomics+Age-RF", RAD + ["age_at_initial_pathologic"], "RF"),
    ("PrunedRadiomics-LR", RAD_PRUNED, "LR"),
    ("PrunedRadiomics-RF", RAD_PRUNED, "RF"),
]
SHAP_CONFIGS = {"Radiomics-LR", "Radiomics-RF", "PrunedRadiomics-LR", "PrunedRadiomics-RF"}


def shap_values(model, kind, Xtr, Xte):
    Ztr = model[:-1].transform(Xtr)
    Zte = model[:-1].transform(Xte)
    clf = model[-1]
    if kind == "LR":
        ex = shap.LinearExplainer(clf, Ztr)
        return np.asarray(ex.shap_values(Zte))
    ex = shap.TreeExplainer(clf)
    sv = ex.shap_values(Zte)
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[..., 1]
    return sv


def boot_ci(y, p, n=2000, rng=None):
    rng = rng or np.random.default_rng(SEED)
    aucs = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx))
        if len(np.unique(y[b])) < 2:
            continue
        aucs.append(roc_auc_score(y[b], p[b]))
    return np.percentile(aucs, [2.5, 97.5])


def run_cv(task, cfg, feats, kind, y, mask, collect_shap=False, n_repeats=N_REPEATS, seed=SEED):
    X = df.loc[mask, feats].reset_index(drop=True)
    yy = y[mask].values.astype(int)
    per_rep, oof_all, shap_imp, shap_store = [], [], [], []
    for r in range(n_repeats):
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed + r)
        oof = np.zeros(len(yy))
        S = np.zeros((len(yy), len(feats)))
        for tr, te in skf.split(X, yy):
            m = make_model(kind).fit(X.iloc[tr], yy[tr])
            oof[te] = m.predict_proba(X.iloc[te])[:, 1]
            if collect_shap:
                S[te] = shap_values(m, kind, X.iloc[tr], X.iloc[te])
        per_rep.append({"repeat": r, "auc": roc_auc_score(yy, oof),
                        "auprc": average_precision_score(yy, oof),
                        "brier": brier_score_loss(yy, oof)})
        oof_all.append(oof)
        if collect_shap:
            shap_imp.append(np.abs(S).mean(0))
            shap_store.append(S)
    return pd.DataFrame(per_rep), np.array(oof_all), yy, X, \
        (np.array(shap_imp) if collect_shap else None), (np.array(shap_store) if collect_shap else None)


def loso(task, feats, kind, y, mask):
    d = df.loc[mask].reset_index(drop=True)
    yy = y[mask].values.astype(int)
    X = d[feats]
    pooled_p = np.full(len(yy), np.nan)
    rows = []
    for site in ["DU", "HT", "CS", "FG"]:
        te = (d["institution"] == site).values
        tr = ~te
        m = make_model(kind).fit(X[tr], yy[tr])
        p = m.predict_proba(X[te])[:, 1]
        pooled_p[te] = p
        auc = roc_auc_score(yy[te], p) if len(np.unique(yy[te])) == 2 else np.nan
        rows.append({"site": site, "n": int(te.sum()), "n_pos": int(yy[te].sum()), "auc": auc})
    ok = ~np.isnan(pooled_p)
    rows.append({"site": "pooled", "n": int(ok.sum()), "n_pos": int(yy[ok].sum()),
                 "auc": roc_auc_score(yy[ok], pooled_p[ok])})
    return pd.DataFrame(rows)


def stability(imp, feats, k=10):
    R = imp.shape[0]
    ranks = np.array([stats.rankdata(-v) for v in imp])
    rhos, jac = [], []
    tops = [set(np.argsort(-v)[:k]) for v in imp]
    for i in range(R):
        for j in range(i + 1, R):
            rhos.append(stats.spearmanr(imp[i], imp[j])[0])
            jac.append(len(tops[i] & tops[j]) / len(tops[i] | tops[j]))
    freq = np.zeros(len(feats))
    for t in tops:
        freq[list(t)] += 1

    m, n = ranks.shape
    Rj = ranks.sum(0)
    W = 12 * ((Rj - Rj.mean()) ** 2).sum() / (m ** 2 * (n ** 3 - n))
    return {"spearman_median": float(np.median(rhos)), "spearman_iqr": [float(np.percentile(rhos, 25)), float(np.percentile(rhos, 75))],
            "jaccard_top10_median": float(np.median(jac)), "jaccard_top10_iqr": [float(np.percentile(jac, 25)), float(np.percentile(jac, 75))],
            "kendall_W": float(W)}, freq / R, np.array(rhos), np.array(jac)


if __name__ != "lib":
    perf_rows, loso_rows, stab_rows = [], [], []
    imp_tables, freq_tables, dist_store = {}, {}, {}
    for task in TASKS:
        y = task_labels(task)
        mask = y.notna()
        n, npos = int(mask.sum()), int(y[mask].sum())
        print(f"\n=== {task}: n={n}, positives={npos}", flush=True)
        for cfg, feats, kind in CONFIGS:
            rep, oof, yy, X, imp, S = run_cv(task, cfg, feats, kind, y, mask, collect_shap=(cfg in SHAP_CONFIGS))
            mean_oof = oof.mean(0)
            lo, hi = boot_ci(yy, mean_oof)
            perf_rows.append({"task": task, "config": cfg, "n": n, "n_pos": npos, "n_features": len(feats),
                              "auc_mean": rep.auc.mean(), "auc_rep_p2.5": rep.auc.quantile(.025), "auc_rep_p97.5": rep.auc.quantile(.975),
                              "auc_avgpred": roc_auc_score(yy, mean_oof), "auc_avgpred_ci_lo": lo, "auc_avgpred_ci_hi": hi,
                              "auprc_mean": rep.auprc.mean(), "prevalence": npos / n, "brier_mean": rep.brier.mean()})
            np.save(f"{ROOT}/results/oof_{task}_{cfg}.npy", oof)
            np.save(f"{ROOT}/results/y_{task}.npy", yy)
            print(f"  {cfg:22s} AUC={rep.auc.mean():.3f} [{rep.auc.quantile(.025):.3f}-{rep.auc.quantile(.975):.3f}] "
                  f"avgpred={roc_auc_score(yy, mean_oof):.3f} ({lo:.3f}-{hi:.3f})", flush=True)
            if cfg != "Clinical-LR":
                L = loso(task, feats, kind, y, mask); L.insert(0, "config", cfg); L.insert(0, "task", task)
                loso_rows.append(L)
            if imp is not None:
                st, freq, rhos, jac = stability(imp, feats)
                st.update({"task": task, "config": cfg, "n_features": len(feats)})
                stab_rows.append(st)
                key = f"{task}|{cfg}"
                imp_tables[key] = pd.Series(imp.mean(0), index=feats)
                freq_tables[key] = pd.Series(freq, index=feats)
                dist_store[key] = {"rho": rhos.tolist(), "jac": jac.tolist()}

                np.save(f"{ROOT}/results/shap_{task}_{cfg}.npy", S.mean(0))
                X.to_csv(f"{ROOT}/results/X_{task}_{cfg}.csv", index=False)

    pd.DataFrame(perf_rows).to_csv(f"{ROOT}/results/performance_cv.csv", index=False)
    pd.concat(loso_rows).to_csv(f"{ROOT}/results/performance_loso.csv", index=False)
    pd.DataFrame(stab_rows).to_csv(f"{ROOT}/results/shap_stability.csv", index=False)
    pd.DataFrame(imp_tables).to_csv(f"{ROOT}/results/shap_mean_abs.csv")
    pd.DataFrame(freq_tables).to_csv(f"{ROOT}/results/shap_top10_freq.csv")
    json.dump(dist_store, open(f"{ROOT}/results/shap_stability_dist.json", "w"))


    agree = []
    for task in TASKS:
        for a, b in [("Radiomics-LR", "Radiomics-RF"), ("PrunedRadiomics-LR", "PrunedRadiomics-RF")]:
            ia, ib = imp_tables[f"{task}|{a}"], imp_tables[f"{task}|{b}"]
            ta, tb = set(ia.nlargest(10).index), set(ib.nlargest(10).index)
            agree.append({"task": task, "pair": f"{a} vs {b}", "spearman": stats.spearmanr(ia, ib)[0],
                          "top10_overlap": len(ta & tb), "jaccard_top10": len(ta & tb) / len(ta | tb)})
    pd.DataFrame(agree).to_csv(f"{ROOT}/results/shap_cross_model_agreement.csv", index=False)


    uni = []
    for task in TASKS:
        y = task_labels(task); mask = y.notna()
        for f in RAD:
            v = df.loc[mask, f]; yy = y[mask]
            ok = v.notna()
            a, b = v[ok & (yy == 1)], v[ok & (yy == 0)]
            if len(a) < 3 or len(b) < 3:
                continue
            U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            uni.append({"task": task, "feature": f, "n": int(ok.sum()), "auc_uni": U / (len(a) * len(b)),
                        "median_pos": a.median(), "median_neg": b.median(), "p": p})
    uni = pd.DataFrame(uni)
    uni["q_fdr"] = uni.groupby("task")["p"].transform(lambda p: multipletests(p, method="fdr_bh")[1])
    uni.to_csv(f"{ROOT}/results/univariable.csv", index=False)

    meta = {"n_patients": int(len(df)), "n_rad_features": len(RAD), "n_rad_pruned": len(RAD_PRUNED),
            "rad_features": RAD, "rad_pruned": RAD_PRUNED, "n_repeats": N_REPEATS, "n_folds": N_FOLDS,
            "institutions": df["institution"].value_counts().to_dict(),
            "seq": {f"pre{a}_post{b}": int(n) for (a, b), n in df.groupby(["has_pre", "has_post"]).size().items()}}
    json.dump(meta, open(f"{ROOT}/results/meta.json", "w"), indent=1)
    print("done")
