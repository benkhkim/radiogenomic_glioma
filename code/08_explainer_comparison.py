import sys
import json
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.inspection import permutation_importance

ROOT = sys.argv[1]
TASKS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["IDHwt", "Codel", "RNA_R2", "Grade3"]
src = open(f"{ROOT}/src/02_model_and_explain.py").read()
ns = {"__name__": "lib"}
sys.argv = [sys.argv[0], ROOT]
exec(compile(src, "lib", "exec"), ns)
df, RAD = ns["df"], ns["RAD"]
B = 50
SPLITS = 30
N_PERM_REPEATS = 3
K = 10
KG = 3


def group_of(f):
    if f.startswith("shape_"):
        return "Shape"
    if f.startswith("loc_"):
        return "Location"
    if f.startswith("enh_"):
        return "Enhancement"
    if f.startswith("has_"):
        return "Acquisition"
    if f.endswith("tumor_ring_ratio"):
        return "Peritumoural contrast"
    seq = {"pre": "pre-contrast T1", "flair": "FLAIR", "post": "post-contrast T1"}[f.split("_")[0]]
    return ("Texture, " if "_glcm_" in f else "Intensity, ") + seq


GROUPS = [group_of(f) for f in RAD]
GNAMES = sorted(set(GROUPS))
GIDX = {g: [i for i, x in enumerate(GROUPS) if x == g] for g in GNAMES}


def fit(kind, X, y):
    m = ns["make_model"](kind)
    if kind == "RF":
        m.set_params(clf__n_jobs=1)
    return m.fit(X, y)


def grouped(S):
    return np.array([np.abs(S[:, GIDX[g]].sum(1)).mean() for g in GNAMES])


def explain(kind, m, Xtr, Xall, yall, seed):
    Ztr = m[:-1].transform(Xtr)
    Zall = m[:-1].transform(Xall)
    clf = m[-1]
    out, grp = {}, {}
    pi = permutation_importance(m, Xall, yall, scoring="roc_auc", n_repeats=N_PERM_REPEATS, random_state=seed, n_jobs=1)
    out["Permutation"] = np.clip(pi.importances_mean, 0, None)
    bg = Ztr if len(Ztr) <= 100 else Ztr[np.random.default_rng(seed).choice(len(Ztr), 100, replace=False)]
    if kind == "LR":
        S = np.asarray(shap.LinearExplainer(clf, Ztr).shap_values(Zall))
        out["SHAP (interventional)"] = np.abs(S).mean(0)
        grp["SHAP (interventional)"] = grouped(S)
        out["Coefficient"] = np.abs(clf.coef_[0])
    else:
        S = np.asarray(shap.TreeExplainer(clf, data=bg, feature_perturbation="interventional").shap_values(Zall, check_additivity=False))
        S = S[..., 1] if S.ndim == 3 else S
        out["SHAP (interventional)"] = np.abs(S).mean(0)
        grp["SHAP (interventional)"] = grouped(S)
        S2 = np.asarray(shap.TreeExplainer(clf).shap_values(Zall))
        S2 = S2[..., 1] if S2.ndim == 3 else S2
        out["SHAP (path-dependent)"] = np.abs(S2).mean(0)
        grp["SHAP (path-dependent)"] = grouped(S2)
        out["Impurity (MDI)"] = clf.feature_importances_
    return out, grp


def pair_stats(M, k):
    rho, jac = [], []
    tops = [set(np.argsort(-v)[:k]) for v in M]
    for i in range(len(M)):
        for j in range(i + 1, len(M)):
            rho.append(stats.spearmanr(M[i], M[j])[0])
            jac.append(len(tops[i] & tops[j]) / len(tops[i] | tops[j]))
    return np.array(rho), np.array(jac)


def halves(y, n, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    k_pos = max(2, min(int(round(n * len(pos) / len(y))), len(pos) // 2))
    k_neg = n - k_pos
    p, q = rng.permutation(pos), rng.permutation(neg)
    return np.r_[p[:k_pos], q[:k_neg]], np.r_[p[k_pos:2 * k_pos], q[k_neg:2 * k_neg]]


for task in TASKS:
    rng = np.random.default_rng({"IDHwt": 101, "Codel": 102, "RNA_R2": 103, "Grade3": 104}[task])
    y = ns["task_labels"](task)
    mask = y.notna()
    X = df.loc[mask, RAD].reset_index(drop=True)
    yy = y[mask].values.astype(int)
    N = len(yy)
    boot = {}
    bootg = {}
    for b in range(B):
        while True:
            idx = rng.choice(N, N)
            if 3 <= yy[idx].sum() <= N - 3:
                break
        for kind in ["LR", "RF"]:
            m = fit(kind, X.iloc[idx], yy[idx])
            o, g = explain(kind, m, X.iloc[idx], X, yy, seed=b)
            for k, v in o.items():
                boot.setdefault((kind, k), []).append(v)
            for k, v in g.items():
                bootg.setdefault((kind, k), []).append(v)
        print(task, "boot", b, flush=True)
    half = {}
    halfg = {}
    n_half = N // 2
    for s in range(SPLITS):
        a_idx, b_idx = halves(yy, n_half, rng)
        for kind in ["LR", "RF"]:
            pair, pairg = [], []
            for idx in (a_idx, b_idx):
                m = fit(kind, X.iloc[idx], yy[idx])
                o, g = explain(kind, m, X.iloc[idx], X, yy, seed=1000 + s)
                pair.append(o)
                pairg.append(g)
            for k in pair[0]:
                half.setdefault((kind, k), []).append((pair[0][k], pair[1][k]))
            for k in pairg[0]:
                halfg.setdefault((kind, k), []).append((pairg[0][k], pairg[1][k]))
        print(task, "half", s, flush=True)

    rows, grows, dist = [], [], {}
    for (kind, meas), M in boot.items():
        M = np.array(M)
        br, bj = pair_stats(M, K)
        hr = np.array([stats.spearmanr(a, b)[0] for a, b in half[(kind, meas)]])
        hj = np.array([len(set(np.argsort(-a)[:K]) & set(np.argsort(-b)[:K])) / len(set(np.argsort(-a)[:K]) | set(np.argsort(-b)[:K])) for a, b in half[(kind, meas)]])
        rows.append({"task": task, "model": kind, "measure": meas, "boot_rho_median": np.median(br), "boot_jac_median": np.median(bj),
                     "half_n": n_half, "half_rho_median": np.nanmedian(hr), "half_rho_q1": np.nanpercentile(hr, 25), "half_rho_q3": np.nanpercentile(hr, 75),
                     "half_jac_median": np.median(hj)})
        dist[f"{kind}|{meas}"] = {"boot_rho": br.tolist(), "half_rho": hr.tolist()}
    for (kind, meas), M in bootg.items():
        M = np.array(M)
        br, bj = pair_stats(M, KG)
        hr = np.array([stats.spearmanr(a, b)[0] for a, b in halfg[(kind, meas)]])
        top1 = np.mean([np.argmax(a) == np.argmax(b) for a, b in halfg[(kind, meas)]])
        mean_imp = M.mean(0)
        order = np.argsort(-mean_imp)
        grows.append({"task": task, "model": kind, "measure": meas, "n_groups": len(GNAMES),
                      "boot_rho_median": np.median(br), "boot_top3_jac_median": np.median(bj),
                      "half_n": n_half, "half_rho_median": np.nanmedian(hr), "half_top1_agreement": top1,
                      "top3_groups": "; ".join(GNAMES[i] for i in order[:3])})
        dist[f"{kind}|{meas}|grouped"] = {"boot_rho": br.tolist(), "half_rho": hr.tolist()}

    avg = {key: np.array(v).mean(0) for key, v in boot.items()}
    crows = []
    for a, b in [(("LR", "SHAP (interventional)"), ("RF", "SHAP (interventional)")),
                 (("LR", "SHAP (interventional)"), ("RF", "SHAP (path-dependent)")),
                 (("LR", "Permutation"), ("RF", "Permutation")),
                 (("LR", "Coefficient"), ("RF", "Impurity (MDI)")),
                 (("RF", "SHAP (interventional)"), ("RF", "SHAP (path-dependent)")),
                 (("LR", "SHAP (interventional)"), ("LR", "Permutation")),
                 (("RF", "SHAP (interventional)"), ("RF", "Permutation"))]:
        va, vb = avg[a], avg[b]
        ta, tb = set(np.argsort(-va)[:K]), set(np.argsort(-vb)[:K])
        crows.append({"task": task, "a": f"{a[0]} {a[1]}", "b": f"{b[0]} {b[1]}", "spearman": stats.spearmanr(va, vb)[0], "top10_overlap": len(ta & tb)})
    gavg = {key: np.array(v).mean(0) for key, v in bootg.items()}
    for a, b in [(("LR", "SHAP (interventional)"), ("RF", "SHAP (interventional)"))]:
        va, vb = gavg[a], gavg[b]
        crows.append({"task": task, "a": f"{a[0]} {a[1]} [grouped]", "b": f"{b[0]} {b[1]} [grouped]", "spearman": stats.spearmanr(va, vb)[0],
                      "top10_overlap": len(set(np.argsort(-va)[:KG]) & set(np.argsort(-vb)[:KG]))})

    pd.DataFrame(rows).to_csv(f"{ROOT}/results/explainer_stability_{task}.csv", index=False)
    pd.DataFrame(grows).to_csv(f"{ROOT}/results/group_stability_{task}.csv", index=False)
    pd.DataFrame(crows).to_csv(f"{ROOT}/results/explainer_agreement_{task}.csv", index=False)
    json.dump(dist, open(f"{ROOT}/results/explainer_dist_{task}.json", "w"))
    print(pd.DataFrame(rows).round(3).to_string())
    print(pd.DataFrame(grows).round(3).to_string())
    print(pd.DataFrame(crows).round(3).to_string())

pd.DataFrame({"feature": RAD, "group": GROUPS}).to_csv(f"{ROOT}/results/feature_groups.csv", index=False)
