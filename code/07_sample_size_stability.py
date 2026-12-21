import sys
import numpy as np
import pandas as pd
from scipy import stats, optimize

ROOT = sys.argv[1]
src = open(f"{ROOT}/src/02_model_and_explain.py").read()
ns = {"__name__": "lib"}; sys.argv = [sys.argv[0], ROOT]
exec(compile(src, "lib", "exec"), ns)
df, RAD = ns["df"], ns["RAD"]
SPLITS = 50
rng = np.random.default_rng(23)


def stratified_halves(y, n):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    k_pos = int(round(n * len(pos) / len(y)))
    k_pos = max(2, min(k_pos, len(pos) // 2))
    k_neg = n - k_pos
    if k_neg > len(neg) // 2:
        return None
    p, q = rng.permutation(pos), rng.permutation(neg)
    a = np.r_[p[:k_pos], q[:k_neg]]
    b = np.r_[p[k_pos:2 * k_pos], q[k_neg:2 * k_neg]]
    return a, b


def sb(n, r1):
    return n * r1 / (1 + (n - 1) * r1)


rows, fits = [], []
for task in ["IDHwt", "Codel", "RNA_R2", "Grade3"]:
    y = ns["task_labels"](task); mask = y.notna()
    X = df.loc[mask, RAD].reset_index(drop=True); yy = y[mask].values.astype(int)
    N = len(yy)
    sizes = [n for n in (20, 30, 40, 50) if n <= N // 2] + [N // 2]
    for kind in ["LR", "RF"]:
        for n in sizes:
            for s in range(SPLITS):
                h = stratified_halves(yy, n)
                if h is None:
                    continue
                imps = []
                for idx in h:
                    m = ns["make_model"](kind).fit(X.iloc[idx], yy[idx])
                    imps.append(np.abs(ns["shap_values"](m, kind, X.iloc[idx], X)).mean(0))
                rho = stats.spearmanr(imps[0], imps[1])[0]
                t0, t1 = set(np.argsort(-imps[0])[:10]), set(np.argsort(-imps[1])[:10])
                rows.append({"task": task, "model": kind, "n": n, "split": s, "rho": rho,
                             "jaccard_top10": len(t0 & t1) / len(t0 | t1)})
        d = pd.DataFrame(rows)
        d = d[(d.task == task) & (d.model == kind)]
        med = d.groupby("n").rho.median()
        r1, _ = optimize.curve_fit(sb, med.index.values.astype(float), med.values.clip(1e-4, 0.999),
                                   p0=[0.01], bounds=(1e-6, 0.999))
        r1 = float(r1[0])
        n_for = {t: t * (1 - r1) / (r1 * (1 - t)) for t in (0.8, 0.9)}
        fits.append({"task": task, "model": kind, "N_available": N, "r1": r1,
                     "rho_at_max_half": float(med.iloc[-1]), "max_half_n": int(med.index[-1]),
                     "n_for_rho_0.8": n_for[0.8], "n_for_rho_0.9": n_for[0.9]})
        print(fits[-1], flush=True)

pd.DataFrame(rows).to_csv(f"{ROOT}/results/sample_size_stability.csv", index=False)
pd.DataFrame(fits).to_csv(f"{ROOT}/results/sample_size_projection.csv", index=False)
print("done")
