import sys
import importlib.util
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = sys.argv[1]
spec = importlib.util.spec_from_file_location("m", f"{ROOT}/src/02_model_and_explain.py")


src = open(f"{ROOT}/src/02_model_and_explain.py").read()
ns = {"__name__": "lib"}
sys.argv = [sys.argv[0], ROOT]
exec(compile(src, "lib", "exec"), ns)

N_PERM = 200
PERM_REPEATS = 3
rng = np.random.default_rng(7)
rows = []
for task in ["IDHwt", "Codel", "RNA_R2", "Grade3"]:
    y = ns["task_labels"](task)
    mask = y.notna()
    for cfg, feats, kind in ns["CONFIGS"]:
        if cfg not in ("Radiomics-LR", "Radiomics-RF"):
            continue
        n_perm = N_PERM if kind == "LR" else 50
        obs = ns["run_cv"](task, cfg, feats, kind, y, mask, n_repeats=PERM_REPEATS)[0].auc.mean()
        null = []
        for i in range(n_perm):
            yp = y.copy()
            yp[mask] = rng.permutation(y[mask].values)
            null.append(ns["run_cv"](task, cfg, feats, kind, yp, mask, n_repeats=PERM_REPEATS, seed=10_000 + i)[0].auc.mean())
        null = np.array(null)
        p = (1 + (null >= obs).sum()) / (1 + n_perm)
        rows.append({"task": task, "config": cfg, "obs_auc": obs, "null_mean": null.mean(),
                     "null_p95": np.percentile(null, 95), "n_perm": n_perm, "p_perm": p})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{ROOT}/results/permutation_tests.csv", index=False)


cmp_rows = []
B = 2000
for task in ["IDHwt", "Codel", "RNA_R2", "Grade3", "OSC3_proxy"]:
    yy = np.load(f"{ROOT}/results/y_{task}.npy")
    P = {c: np.load(f"{ROOT}/results/oof_{task}_{c}.npy").mean(0) for c, _, _ in ns["CONFIGS"]}
    for a, b in [("Radiomics+Age-LR", "Clinical-LR"), ("Radiomics-LR", "Clinical-LR"),
                 ("Radiomics+Age-RF", "Clinical-LR"), ("Radiomics-LR", "Radiomics-RF")]:
        d_obs = roc_auc_score(yy, P[a]) - roc_auc_score(yy, P[b])
        ds = []
        for _ in range(B):
            i = rng.choice(len(yy), len(yy))
            if len(np.unique(yy[i])) < 2:
                continue
            ds.append(roc_auc_score(yy[i], P[a][i]) - roc_auc_score(yy[i], P[b][i]))
        ds = np.array(ds)
        p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
        cmp_rows.append({"task": task, "model_a": a, "model_b": b, "delta_auc": d_obs,
                         "ci_lo": np.percentile(ds, 2.5), "ci_hi": np.percentile(ds, 97.5), "p_boot": min(1.0, max(p, 1 / B))})
pd.DataFrame(cmp_rows).to_csv(f"{ROOT}/results/auc_comparisons.csv", index=False)
print(pd.DataFrame(cmp_rows).round(3).to_string())
