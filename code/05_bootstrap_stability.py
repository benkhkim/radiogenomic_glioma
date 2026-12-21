import sys, json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = sys.argv[1]
src = open(f"{ROOT}/src/02_model_and_explain.py").read()
ns = {"__name__": "lib"}; sys.argv = [sys.argv[0], ROOT]
exec(compile(src, "lib", "exec"), ns)
df, RAD = ns["df"], ns["RAD"]
B = 100
rng = np.random.default_rng(11)
uni = pd.read_csv(f"{ROOT}/results/univariable.csv")


def pair_stats(M, k=10):
    rho, jac = [], []
    tops = [set(np.argsort(-v)[:k]) for v in M]
    for i in range(len(M)):
        for j in range(i + 1, len(M)):
            rho.append(stats.spearmanr(M[i], M[j])[0])
            jac.append(len(tops[i] & tops[j]) / len(tops[i] | tops[j]))
    return np.array(rho), np.array(jac)


rows, dist, boot_imp = [], {}, {}
for task in ["IDHwt", "Codel", "RNA_R2", "Grade3"]:
    y = ns["task_labels"](task); mask = y.notna()
    X = df.loc[mask, RAD].reset_index(drop=True); yy = y[mask].values.astype(int)
    sites = df.loc[mask, "institution"].values
    sig = set(uni[(uni.task == task) & (uni.q_fdr < 0.05)].feature)
    for kind in ["LR", "RF"]:
        Mb = []
        for b in range(B):
            while True:
                idx = rng.choice(len(yy), len(yy))
                if 3 <= yy[idx].sum() <= len(idx) - 3:
                    break
            m = ns["make_model"](kind).fit(X.iloc[idx], yy[idx])
            S = ns["shap_values"](m, kind, X.iloc[idx], X)
            Mb.append(np.abs(S).mean(0))
        Mb = np.array(Mb)
        Ms = []
        for s in ["DU", "HT", "CS", "FG"]:
            tr = sites != s
            m = ns["make_model"](kind).fit(X[tr], yy[tr])
            Ms.append(np.abs(ns["shap_values"](m, kind, X[tr], X)).mean(0))
        Ms = np.array(Ms)
        rb, jb = pair_stats(Mb); rs, js = pair_stats(Ms)
        top10_full = set(np.array(RAD)[np.argsort(-Mb.mean(0))[:10]])
        freq = pd.Series([(np.argsort(-v)[:10] == j).any() for v in Mb for j in range(len(RAD))]).values.reshape(B, -1).mean(0)
        rows.append({"task": task, "model": kind,
                     "boot_rho_median": np.median(rb), "boot_rho_q1": np.percentile(rb, 25), "boot_rho_q3": np.percentile(rb, 75),
                     "boot_jac_median": np.median(jb), "boot_jac_q1": np.percentile(jb, 25), "boot_jac_q3": np.percentile(jb, 75),
                     "site_rho_median": np.median(rs), "site_jac_median": np.median(js),
                     "n_features_top10_in_>=80pct_boot": int((freq >= 0.8).sum()),
                     "n_features_ever_top10": int((freq > 0).sum()),
                     "n_fdr_sig_univariable": len(sig), "top10_overlap_with_fdr_sig": len(top10_full & sig)})
        dist[f"{task}|{kind}"] = {"boot_rho": rb.tolist(), "boot_jac": jb.tolist(), "site_rho": rs.tolist(), "site_jac": js.tolist()}
        boot_imp[f"{task}|{kind}"] = pd.Series(Mb.mean(0), index=RAD)
        pd.Series(freq, index=RAD).to_csv(f"{ROOT}/results/boot_top10_freq_{task}_{kind}.csv")
        print(rows[-1], flush=True)

pd.DataFrame(rows).to_csv(f"{ROOT}/results/bootstrap_stability.csv", index=False)
json.dump(dist, open(f"{ROOT}/results/bootstrap_stability_dist.json", "w"))
pd.DataFrame(boot_imp).to_csv(f"{ROOT}/results/bootstrap_mean_abs_shap.csv")


ag = []
for task in ["IDHwt", "Codel", "RNA_R2", "Grade3"]:
    a, b = boot_imp[f"{task}|LR"], boot_imp[f"{task}|RF"]
    ta, tb = set(a.nlargest(10).index), set(b.nlargest(10).index)
    ag.append({"task": task, "spearman_LR_RF": stats.spearmanr(a, b)[0], "top10_overlap": len(ta & tb),
               "shared_top10": "; ".join(sorted(ta & tb))})
pd.DataFrame(ag).to_csv(f"{ROOT}/results/bootstrap_cross_model.csv", index=False)
print(pd.DataFrame(ag).to_string())
