import sys
import json
import numpy as np
import pandas as pd
from scipy import stats, optimize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from joblib import Parallel, delayed

ROOT = sys.argv[1]
PART = sys.argv[2]
ARGS = sys.argv[3:]
src = open(f"{ROOT}/src/02_model_and_explain.py").read()
ns = {"__name__": "lib"}
sys.argv = [sys.argv[0], ROOT]
exec(compile(src, "lib", "exec"), ns)
df, RAD = ns["df"], ns["RAD"]
OUT = f"{ROOT}/results_sensitivity"
import os
os.makedirs(OUT, exist_ok=True)
import logging
logging.getLogger('shap').setLevel(logging.ERROR)
import warnings
warnings.filterwarnings('ignore')
TASKS4 = ["IDHwt", "Codel", "RNA_R2", "Grade3"]
NJ = 2


def fit(kind, X, y):
    m = ns["make_model"](kind)
    if kind == "RF":
        m.set_params(clf__n_jobs=1)
    return m.fit(X, y)


def shap_matrix(m, kind, Xtr, Xex):
    return ns["shap_values"](m, kind, Xtr, Xex)


def imp(m, kind, Xtr, Xex):
    return np.abs(shap_matrix(m, kind, Xtr, Xex)).mean(0)


def sb(n, r1):
    n = np.asarray(n, dtype=float)
    return n * r1 / (1 + (n - 1) * r1)


def fit_sb(n, rho):
    n = np.asarray(n, dtype=float); rho = np.clip(np.asarray(rho, dtype=float), 1e-4, 0.999)
    r1, _ = optimize.curve_fit(sb, n, rho, p0=[0.01], bounds=(1e-6, 0.999))
    return float(r1[0])


def n_for(r1, t):
    return t * (1 - r1) / (r1 * (1 - t))


def task_xy(task, feats=None, mask_extra=None):
    feats = feats or RAD
    y = ns["task_labels"](task); mask = y.notna()
    if mask_extra is not None:
        mask = mask & mask_extra
    X = df.loc[mask, feats].reset_index(drop=True)
    return X, y[mask].values.astype(int), df.loc[mask, "Patient"].values


def strat_take(y, k, rng, exclude=None):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if exclude is not None:
        pos, neg = np.setdiff1d(pos, exclude), np.setdiff1d(neg, exclude)
    kp = int(round(k * (y == 1).mean())); kp = max(2, min(kp, len(pos)))
    kn = k - kp
    return np.r_[rng.choice(pos, kp, replace=False), rng.choice(neg, kn, replace=False)]


def halves(y, n, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    kp = int(round(n * len(pos) / len(y))); kp = max(2, min(kp, len(pos) // 2)); kn = n - kp
    if kn > len(neg) // 2:
        return None
    p, q = rng.permutation(pos), rng.permutation(neg)
    return np.r_[p[:kp], q[:kn]], np.r_[p[kp:2 * kp], q[kn:2 * kn]]


def sizes_for(N):
    return [n for n in (20, 30, 40, 50) if n <= N // 2] + [N // 2]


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


def cv_auc_and_imp(kind, X, y, reps, seed=2026):
    aucs, imps = [], []
    for r in range(reps):
        skf = StratifiedKFold(5, shuffle=True, random_state=seed + r)
        oof = np.zeros(len(y)); I = np.zeros(X.shape[1]); w = 0
        for tr, te in skf.split(X, y):
            m = fit(kind, X.iloc[tr], y[tr]); oof[te] = m.predict_proba(X.iloc[te])[:, 1]
            S = shap_matrix(m, kind, X.iloc[tr], X.iloc[te]); I += np.abs(S).sum(0); w += len(te)
        aucs.append(roc_auc_score(y, oof)); imps.append(I / w)
    return float(np.mean(aucs)), np.mean(imps, 0)


def lr_rf(X, y, reps, seed=2026):
    a_lr, i_lr = cv_auc_and_imp("LR", X, y, reps, seed)
    a_rf, i_rf = cv_auc_and_imp("RF", X, y, reps, seed)
    t1, t2 = set(np.argsort(-i_lr)[:10]), set(np.argsort(-i_rf)[:10])
    return {"auc_LR": a_lr, "auc_RF": a_rf, "rho_LR_RF": stats.spearmanr(i_lr, i_rf)[0], "top10_shared": len(t1 & t2)}


if PART == "who":
    s = pd.read_csv(f"{ROOT}/data/cbioportal_lgggbm_tcga_pub_data_clinical_sample.txt", sep="\t", comment="#")
    s = s.rename(columns={"PATIENT_ID": "PID"})
    cols = ["PID", "IDH_STATUS", "IDH_CODEL_SUBTYPE", "TERT_PROMOTER_STATUS", "CHR_7_GAIN_CHR_10_LOSS", "GRADE"]
    d = df[["Patient", "histological_type", "neoplasm_histologic_grade"]].assign(PID=df.Patient.str.replace("_", "-")).merge(s[cols], on="PID", how="left")
    egfr = None
    if ARGS:
        c = pd.read_csv(ARGS[0], sep="\t", comment="#")
        row = c[c.iloc[:, 0] == "EGFR"].iloc[0, 2:] if "Entrez_Gene_Id" in c.columns else c[c.iloc[:, 0] == "EGFR"].iloc[0, 1:]
        egfr = pd.Series(row.values, index=[x[:12] for x in row.index]).astype(float)
        egfr = egfr[~egfr.index.duplicated()]
        d["EGFR_amp"] = d.PID.map(lambda p: (egfr.get(p, np.nan) >= 2) if p in egfr.index else np.nan)
    wt = d[d.IDH_STATUS == "WT"].copy()
    tert = wt.TERT_PROMOTER_STATUS.eq("Mutant")
    c710 = wt.CHR_7_GAIN_CHR_10_LOSS.astype(str).str.contains("Gain chr 7 & loss chr 10", case=False)
    crit = tert | c710
    if egfr is not None:
        crit = crit | wt.EGFR_amp.eq(True)
    summary = {"n_IDHwt": int(len(wt)),
               "TERT_mutant": int(tert.sum()), "TERT_wildtype": int(wt.TERT_PROMOTER_STATUS.eq("WT").sum()),
               "TERT_unknown": int(wt.TERT_PROMOTER_STATUS.isna().sum()),
               "chr7gain_chr10loss": int(c710.sum()), "chr7_10_values": wt.CHR_7_GAIN_CHR_10_LOSS.astype(str).value_counts().to_dict(),
               "EGFR_amp": (int(wt.EGFR_amp.eq(True).sum()) if egfr is not None else None),
               "EGFR_known": (int(wt.EGFR_amp.notna().sum()) if egfr is not None else None),
               "any_molecular_GBM_criterion": int(crit.sum()),
               "grade_III_among_IDHwt": int((wt.neoplasm_histologic_grade == 2).sum()),
               "histology_IDHwt": wt.histological_type.astype(str).value_counts().to_dict()}
    wt.assign(meets_any=crit.values).to_csv(f"{OUT}/who2021_idhwt_cases.csv", index=False)
    json.dump(summary, open(f"{OUT}/who2021_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))

elif PART == "labels":
    REPS = 10
    both = df["IDH_STATUS"].notna() & df["OncosignCluster"].notna()
    d = df[both]
    meas = (d.IDH_STATUS == "WT").astype(int).values; prox = (d.OncosignCluster == 3).astype(int).values
    tp = int(((prox == 1) & (meas == 1)).sum()); fp = int(((prox == 1) & (meas == 0)).sum())
    fn = int(((prox == 0) & (meas == 1)).sum()); tn = int(((prox == 0) & (meas == 0)).sum())
    conf = {"n": int(both.sum()), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "discordant": fp + fn,
            "kappa": None}
    po = (tp + tn) / conf["n"]; pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / conf["n"] ** 2
    conf["kappa"] = (po - pe) / (1 - pe)
    X = d[RAD].reset_index(drop=True)
    rows = []
    for lab, yy in [("measured_same_patients", meas), ("proxy_same_patients", prox)]:
        r = lr_rf(X, yy, REPS); r.update({"analysis": lab, "n": len(yy), "n_pos": int(yy.sum()), "rep": 0}); rows.append(r); print(r, flush=True)

    def prev_matched(rep):
        rng = np.random.default_rng(1000 + rep)
        pos = np.where(meas == 1)[0]; drop = rng.choice(pos, int(meas.sum()) - int(prox.sum()), replace=False)
        keep = np.setdiff1d(np.arange(len(meas)), drop)
        r = lr_rf(X.iloc[keep].reset_index(drop=True), meas[keep], REPS, seed=3000 + rep)
        r.update({"analysis": "measured_prevalence_matched", "n": len(keep), "n_pos": int(meas[keep].sum()), "rep": rep})
        return r
    rows += Parallel(n_jobs=NJ)(delayed(prev_matched)(i) for i in range(20))

    Xf, yf, _ = task_xy("IDHwt")

    def perturb(k, rep):
        rng = np.random.default_rng(5000 + 100 * k + rep)
        y2 = yf.copy()
        if k:
            a = rng.choice(np.where(yf == 1)[0], k, replace=False); b = rng.choice(np.where(yf == 0)[0], k, replace=False)
            y2[a] = 0; y2[b] = 1
        r = lr_rf(Xf, y2, REPS, seed=7000 + rep)
        r.update({"analysis": "label_perturbation", "swaps": k, "label_errors": 2 * k, "n": len(y2), "n_pos": int(y2.sum()), "rep": rep})
        return r
    rows += Parallel(n_jobs=NJ)(delayed(perturb)(k, i) for k in (0, 3, 6, 9, 12) for i in range(15))
    pd.DataFrame(rows).to_csv(f"{OUT}/label_analyses.csv", index=False)
    json.dump(conf, open(f"{OUT}/proxy_confusion.json", "w"), indent=1)
    print(conf)

elif PART == "explainsets":
    NTR, SPL = 25, 50

    def one(task, kind, s):
        X, y, _ = task_xy(task)
        rng = np.random.default_rng(40000 + 1000 * TASKS4.index(task) + s)
        a = strat_take(y, NTR, rng); b = strat_take(y, NTR, rng, exclude=a)
        rest = np.setdiff1d(np.arange(len(y)), np.r_[a, b]); rr = rng.permutation(rest)
        rest_y = y[rr]
        c1 = np.r_[rr[rest_y == 1][::2], rr[rest_y == 0][::2]]; c2 = np.setdiff1d(rest, c1)
        ma, mb = fit(kind, X.iloc[a], y[a]), fit(kind, X.iloc[b], y[b])
        out = {}
        out["full_cohort"] = (imp(ma, kind, X.iloc[a], X), imp(mb, kind, X.iloc[b], X))
        out["common_heldout"] = (imp(ma, kind, X.iloc[a], X.iloc[rest]), imp(mb, kind, X.iloc[b], X.iloc[rest]))
        out["separate_heldout"] = (imp(ma, kind, X.iloc[a], X.iloc[c1]), imp(mb, kind, X.iloc[b], X.iloc[c2]))
        out["own_training"] = (imp(ma, kind, X.iloc[a], X.iloc[a]), imp(mb, kind, X.iloc[b], X.iloc[b]))
        pa = permutation_importance(ma, X.iloc[c1], y[c1], scoring="roc_auc", n_repeats=3, random_state=s).importances_mean
        pb = permutation_importance(mb, X.iloc[c2], y[c2], scoring="roc_auc", n_repeats=3, random_state=s).importances_mean
        pfa = permutation_importance(ma, X, y, scoring="roc_auc", n_repeats=3, random_state=s).importances_mean
        pfb = permutation_importance(mb, X, y, scoring="roc_auc", n_repeats=3, random_state=s).importances_mean
        res = []
        for k, (u, v) in out.items():
            res.append({"task": task, "model": kind, "split": s, "measure": "SHAP", "scheme": k, "rho": stats.spearmanr(u, v)[0]})
        res.append({"task": task, "model": kind, "split": s, "measure": "Permutation", "scheme": "full_cohort", "rho": stats.spearmanr(pfa, pfb)[0]})
        res.append({"task": task, "model": kind, "split": s, "measure": "Permutation", "scheme": "separate_heldout", "rho": stats.spearmanr(pa, pb)[0]})
        return res, len(rest), len(c1), len(c2)
    allr = Parallel(n_jobs=NJ)(delayed(one)(t, k, s) for t in TASKS4 for k in ("LR", "RF") for s in range(SPL))
    rows = [r for res, *_ in allr for r in res]
    sizes = {f"{t}": None for t in TASKS4}
    i = 0
    for t in TASKS4:
        for k in ("LR", "RF"):
            for s in range(SPL):
                _, nr, n1, n2 = allr[i]; sizes[t] = {"n_train_each": NTR, "n_common_heldout": nr, "n_sep1": n1, "n_sep2": n2}; i += 1
    pd.DataFrame(rows).to_csv(f"{OUT}/explanation_sets.csv", index=False)
    json.dump(sizes, open(f"{OUT}/explanation_sets_sizes.json", "w"), indent=1)
    print(pd.DataFrame(rows).groupby(["task", "model", "measure", "scheme"]).rho.median().round(2).to_string())

elif PART == "outer":
    task, kind = ARGS[0], ARGS[1]
    B, INNER = int(ARGS[2]) if len(ARGS) > 2 else 50, 10
    X, y, _ = task_xy(task)
    N = len(y); sizes = sizes_for(N)

    def replicate(b):
        rng = np.random.default_rng(90000 + 1000 * TASKS4.index(task) + b + (0 if kind == "LR" else 500000))
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        bp, bn = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
        up, cp = np.unique(bp, return_counts=True); un, cn = np.unique(bn, return_counts=True)
        uniq = np.r_[up, un]
        Xex = X.iloc[uniq]
        med, xs = [], []
        for n in sizes:
            kp = int(round(n * len(pos) / N)); kp = max(2, kp); kn = n - kp
            rhos, ns_ = [], []
            for s in range(INNER):
                def take(u, c, k):
                    o = rng.permutation(len(u)); A, Bh, ra, rb = [], [], 0, 0
                    for j in o:
                        if ra < k:
                            A += [u[j]] * c[j]; ra += c[j]
                        elif rb < k:
                            Bh += [u[j]] * c[j]; rb += c[j]
                    return A, Bh, ra >= k and rb >= k
                Ap, Bp, okp = take(up, cp, kp); An, Bn, okn = take(un, cn, kn)
                if not (okp and okn):
                    continue
                A, Bh = np.array(Ap + An), np.array(Bp + Bn)
                ia = imp(fit(kind, X.iloc[A], y[A]), kind, X.iloc[A], Xex)
                ib = imp(fit(kind, X.iloc[Bh], y[Bh]), kind, X.iloc[Bh], Xex)
                rhos.append(stats.spearmanr(ia, ib)[0]); ns_.append((len(A) + len(Bh)) / 2)
            if len(rhos) >= 5:
                med.append(np.median(rhos)); xs.append(np.mean(ns_))
        if len(med) < 3:
            return {"b": b, "fit_ok": False}
        r1 = fit_sb(xs, med)
        return {"b": b, "fit_ok": True, "at_lower_bound": r1 <= 1.0001e-6, "n_negative_medians": int((np.array(med) <= 0).sum()),
                "r1": r1, "rho_at_100": float(sb(100, r1)), "rho_at_500": float(sb(500, r1)),
                "n_for_0.7": n_for(r1, 0.7), "n_for_0.8": n_for(r1, 0.8), "n_for_0.9": n_for(r1, 0.9),
                "rho_at_largest": med[-1], "largest_n": xs[-1]}
    res = Parallel(n_jobs=NJ)(delayed(replicate)(b) for b in range(B))
    r = pd.DataFrame(res); r.insert(0, "model", kind); r.insert(0, "task", task)
    r.to_csv(f"{OUT}/outer_bootstrap_{task}_{kind}.csv", index=False)
    ok = r[r.fit_ok]
    print(task, kind, "ok", len(ok), "r1 CI", ok.r1.quantile([.025, .5, .975]).round(4).tolist(),
          "n0.8 CI", ok["n_for_0.8"].quantile([.025, .5, .975]).round(0).tolist(),
          "rho100 CI", ok.rho_at_100.quantile([.025, .5, .975]).round(2).tolist())

elif PART == "curves":
    ss = pd.read_csv(f"{ROOT}/results/sample_size_stability.csv")

    def f_sb(n, r1): return sb(n, r1)
    def f_att(n, r1, c): return c * sb(n, r1)
    def f_pow(n, a, b): return 1 - a * np.asarray(n, float) ** (-b)
    def f_exp(n, c, tau): return c * (1 - np.exp(-np.asarray(n, float) / tau))
    SPECS = {
        "Spearman-Brown (median, unweighted)": (f_sb, [0.01], ([1e-6], [0.999])),
        "Spearman-Brown with ceiling": (f_att, [0.01, 0.9], ([1e-6, 0.05], [0.999, 1.0])),
        "Power law": (f_pow, [1.0, 0.3], ([1e-6, 1e-3], [50, 3])),
        "Saturating exponential": (f_exp, [0.8, 100], ([0.05, 1], [1.0, 1e5])),
    }

    def solve(fn, p, t, nmax=1e6):
        g = lambda n: fn(n, *p) - t
        if g(nmax) < 0:
            return np.inf
        lo, hi = 2.0, nmax
        if g(lo) >= 0:
            return lo
        for _ in range(200):
            mid = (lo + hi) / 2
            if g(mid) >= 0:
                hi = mid
            else:
                lo = mid
        return hi
    rows = []
    for (task, model), d in ss.groupby(["task", "model"], sort=False):
        med = d.groupby("n").rho.median(); x, yv = med.index.values.astype(float), np.clip(med.values, 1e-4, 0.999)
        for name, (fn, p0, bd) in SPECS.items():
            try:
                p, _ = optimize.curve_fit(fn, x, yv, p0=p0, bounds=bd, maxfev=20000)
                pl, _ = optimize.curve_fit(fn, x[:-1], yv[:-1], p0=p0, bounds=bd, maxfev=20000)
                ok = True
            except Exception:
                ok = False
            if not ok:
                rows.append({"task": task, "model": model, "curve": name, "fit_ok": False}); continue
            rows.append({"task": task, "model": model, "curve": name, "fit_ok": True, "params": json.dumps([float(v) for v in p]),
                         "rho_at_100": float(fn(100, *p)), "rho_at_500": float(fn(500, *p)),
                         "n_for_0.8": solve(fn, p, 0.8), "plateau": float(fn(1e7, *p)),
                         "loo_pred_largest": float(fn(x[-1], *pl)), "observed_largest": float(med.values[-1]), "largest_n": int(x[-1]),
                         "loo_abs_error": abs(float(fn(x[-1], *pl)) - float(med.values[-1]))})
        allr = d[["n", "rho"]].dropna()
        r1w = fit_sb(allr.n.values, allr.rho.values)
        z = np.arctanh(np.clip(med.values, -0.999, 0.999))
        r1z, _ = optimize.curve_fit(lambda n, r: np.arctanh(np.clip(sb(n, r), 1e-6, 0.999)), x, z, p0=[0.01], bounds=(1e-6, 0.999))
        for name, r1 in [("Spearman-Brown (all splits)", r1w), ("Spearman-Brown (Fisher z)", float(r1z[0]))]:
            rows.append({"task": task, "model": model, "curve": name, "fit_ok": True, "params": json.dumps([r1]),
                         "rho_at_100": float(sb(100, r1)), "rho_at_500": float(sb(500, r1)), "n_for_0.8": n_for(r1, 0.8), "plateau": 1.0})
    out = pd.DataFrame(rows); out.to_csv(f"{OUT}/curve_sensitivity.csv", index=False)
    print(out[["task", "model", "curve", "rho_at_100", "n_for_0.8", "plateau", "loo_abs_error"]].round(3).to_string())

elif PART == "sim":
    scen, kind = ARGS[0], ARGS[1]
    REPS = int(ARGS[2]) if len(ARGS) > 2 else 30
    TARGET = float(ARGS[3]) if len(ARGS) > 3 else 0.88
    SIZES = [20, 30, 40, 54, 100, 200, 300, 500] + ([1000] if kind == "LR" else [])
    F = [c for c in RAD if not c.startswith("has_")]
    Xr = df[F].copy(); Xr = Xr.fillna(Xr.median())
    U = Xr.rank(pct=True).values * len(Xr) / (len(Xr) + 1)
    Z = stats.norm.ppf(U); C = np.corrcoef(Z, rowvar=False)
    w, V = np.linalg.eigh(C); C = (V * np.clip(w, 1e-6, None)) @ V.T; d_ = np.sqrt(np.diag(C)); C = C / np.outer(d_, d_)
    L = np.linalg.cholesky(C + 1e-9 * np.eye(len(F)))
    sorted_cols = [np.sort(Xr[c].values) for c in F]

    def gen(n, rng):
        z = rng.standard_normal((n, len(F))) @ L.T
        u = stats.norm.cdf(z)
        cols = [np.quantile(sc, uu, method="linear") for sc, uu in zip(sorted_cols, u.T)]
        return pd.DataFrame(np.column_stack(cols), columns=F), z
    y0 = ns["task_labels"]("IDHwt"); m0 = y0.notna()
    Zs = (Z - Z.mean(0)) / Z.std(0)
    lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(Zs[m0.values], y0[m0].values.astype(int))
    beta = lr.coef_[0].copy()
    if scen == "sparse":
        keep = np.argsort(-np.abs(beta))[:5]; b2 = np.zeros_like(beta); b2[keep] = beta[keep]; beta = b2
    elif scen == "sparse15":
        keep = np.argsort(-np.abs(beta))[:15]; b2 = np.zeros_like(beta); b2[keep] = beta[keep]; beta = b2
    elif scen in ("top1", "top3"):
        yy0 = y0[m0].values.astype(float)
        cc = np.array([np.corrcoef(Zs[m0.values, j], yy0)[0, 1] for j in range(Zs.shape[1])])
        k = 1 if scen == "top1" else 3
        keep = np.argsort(-np.abs(cc))[:k]; beta = np.zeros_like(cc); beta[keep] = cc[keep]
    elif scen == "marginal":
        yy0 = y0[m0].values.astype(float)
        beta = np.array([np.corrcoef(Zs[m0.values, j], yy0)[0, 1] for j in range(Zs.shape[1])])
    elif scen == "marginal_sq":
        yy0 = y0[m0].values.astype(float)
        cc = np.array([np.corrcoef(Zs[m0.values, j], yy0)[0, 1] for j in range(Zs.shape[1])]); beta = np.sign(cc) * cc ** 2
    rng0 = np.random.default_rng(11)
    _, zbig = gen(20000, rng0)
    eta0 = zbig @ beta
    eta0 = eta0 / eta0.std()
    ufix = rng0.random(len(eta0))

    def auc_for(s):
        e = s * eta0
        b0 = optimize.brentq(lambda b: (1 / (1 + np.exp(-(b + e)))).mean() - 0.22, -200, 200)
        p = 1 / (1 + np.exp(-(b0 + e)))
        return roc_auc_score(ufix < p, p), b0
    scale = optimize.brentq(lambda s: auc_for(s)[0] - TARGET, 0.05, 30)
    beta = beta / (zbig @ beta).std()
    b0 = auc_for(scale)[1]

    def draw(n, rng):
        X, z = gen(n, rng)
        p = 1 / (1 + np.exp(-(b0 + scale * (z @ beta))))
        y = (rng.random(n) < p).astype(int)
        while y.sum() < 3 or (n - y.sum()) < 3:
            y = (rng.random(n) < p).astype(int)
        return X, y
    Xex, _ = draw(110, np.random.default_rng(12))
    GROUPS = [group_of(f) for f in F]; GN = sorted(set(GROUPS)); GI = {g: [i for i, x in enumerate(GROUPS) if x == g] for g in GN}

    def one(n, r):
        rng = np.random.default_rng(100000 * SIZES.index(n) + r + (7 if kind == "RF" else 0) + (3 if scen == "sparse" else 0))
        (Xa, ya), (Xb, yb) = draw(n, rng), draw(n, rng)
        Sa = shap_matrix(fit(kind, Xa, ya), kind, Xa, Xex); Sb = shap_matrix(fit(kind, Xb, yb), kind, Xb, Xex)
        ia, ib = np.abs(Sa).mean(0), np.abs(Sb).mean(0)
        ga = np.array([np.abs(Sa[:, GI[g]].sum(1)).mean() for g in GN]); gb = np.array([np.abs(Sb[:, GI[g]].sum(1)).mean() for g in GN])
        ta, tb = set(np.argsort(-ia)[:10]), set(np.argsort(-ib)[:10])
        return {"scenario": scen, "model": kind, "n": n, "rep": r, "rho": stats.spearmanr(ia, ib)[0],
                "jaccard_top10": len(ta & tb) / len(ta | tb), "group_rho": stats.spearmanr(ga, gb)[0]}
    res = pd.DataFrame(Parallel(n_jobs=NJ)(delayed(one)(n, r) for n in SIZES for r in range(REPS)))
    res.to_csv(f"{OUT}/simulation_{scen}_{TARGET}_{kind}.csv", index=False)
    med = res.groupby("n").rho.median()
    small = med[med.index <= 54]
    r1s = fit_sb(small.index.values, small.values); r1a = fit_sb(med.index.values, med.values)
    summ = {"scenario": scen, "model": kind, "true_auc": TARGET, "n_features": len(F), "reps": REPS,
            "observed": med.round(4).to_dict(), "observed_jaccard": res.groupby("n").jaccard_top10.median().round(4).to_dict(),
            "observed_group_rho": res.groupby("n").group_rho.median().round(4).to_dict(), "r1_small": r1s, "r1_all": r1a,
            "pred_from_small": {int(n): float(sb(n, r1s)) for n in SIZES},
            "n08_small": n_for(r1s, 0.8), "n08_all": n_for(r1a, 0.8)}
    json.dump(summ, open(f"{OUT}/simulation_{scen}_{TARGET}_{kind}.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))

elif PART == "limits":
    task, kind = ARGS[0], ARGS[1]
    SPL = 30
    SIZE_FREE = [f for f in RAD if not (f in ("shape_volume_vox", "shape_log_volume", "shape_n_slices", "shape_max_area_vox",
                                               "shape_surface_vox", "shape_sv_ratio") or "_glcm_" in f or f.endswith("tumor_ring_ratio"))]
    GROUPS = [group_of(f) for f in RAD]; GN = sorted(set(GROUPS)); GI = {g: [i for i, x in enumerate(GROUPS) if x == g] for g in GN}
    complete = (df.has_pre == 1) & (df.has_post == 1)
    variants = {"all_features": (RAD, None), "complete_sequences": (RAD, complete), "spacing_independent_features": (SIZE_FREE, None)}

    def run(var, n, s):
        feats, mk = variants[var]
        X, y, _ = task_xy(task, feats, mk)
        rng = np.random.default_rng(60000 + 1000 * TASKS4.index(task) + 100 * list(variants).index(var) + 10 * n + s + (0 if kind == "LR" else 7))
        h = halves(y, n, rng)
        if h is None:
            return []
        Sa = shap_matrix(fit(kind, X.iloc[h[0]], y[h[0]]), kind, X.iloc[h[0]], X)
        Sb = shap_matrix(fit(kind, X.iloc[h[1]], y[h[1]]), kind, X.iloc[h[1]], X)
        out = [{"variant": var, "n": n, "split": s, "rho": stats.spearmanr(np.abs(Sa).mean(0), np.abs(Sb).mean(0))[0]}]
        if var == "all_features":
            ga = np.array([np.abs(Sa[:, GI[g]].sum(1)).mean() for g in GN]); gb = np.array([np.abs(Sb[:, GI[g]].sum(1)).mean() for g in GN])
            out.append({"variant": "feature_groups", "n": n, "split": s, "rho": stats.spearmanr(ga, gb)[0]})
        return out
    jobs = []
    for var, (feats, mk) in variants.items():
        _, y, _ = task_xy(task, feats, mk)
        for n in sizes_for(len(y)):
            jobs += [(var, n, s) for s in range(SPL)]
    res = pd.DataFrame([r for rr in Parallel(n_jobs=NJ)(delayed(run)(*j) for j in jobs) for r in rr])
    res.insert(0, "model", kind); res.insert(0, "task", task)
    res.to_csv(f"{OUT}/limits_{task}_{kind}.csv", index=False)
    summ = []
    for var, d in res.groupby("variant"):
        med = d.groupby("n").rho.median(); r1 = fit_sb(med.index.values, med.values)
        summ.append({"task": task, "model": kind, "variant": var, "n_features": (len(variants[var][0]) if var in variants else len(GN)),
                     "n_patients": int(task_xy(task, *variants.get(var, (RAD, None)))[1].size), "largest_n": int(med.index.max()),
                     "rho_at_largest": float(med.iloc[-1]), "r1": r1, "rho_at_100": float(sb(100, r1)), "n_for_0.8": n_for(r1, 0.8)})
    pd.DataFrame(summ).to_csv(f"{OUT}/limits_summary_{task}_{kind}.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string())
