import sys
import argparse
import numpy as np
import pandas as pd
from scipy import optimize


def expected_rho(n, r1):
    n = np.asarray(n, dtype=float)
    return n * r1 / (1 + (n - 1) * r1)


def fit_r1(n, rho):
    n = np.asarray(n, dtype=float)
    rho = np.clip(np.asarray(rho, dtype=float), 1e-4, 0.999)
    if len(n) == 1:
        return float(rho[0] / (n[0] - (n[0] - 1) * rho[0]))
    r1, _ = optimize.curve_fit(lambda x, r: expected_rho(x, r), n, rho, p0=[0.01], bounds=(1e-6, 0.999))
    return float(r1[0])


def required_n(r1, target):
    return target * (1 - r1) / (r1 * (1 - target))


def plan(n, rho, targets=(0.7, 0.8, 0.9), at=(100, 200, 500)):
    r1 = fit_r1(n, rho)
    out = {"r1": r1}
    out.update({f"n_for_rho_{t}": required_n(r1, t) for t in targets})
    out.update({f"expected_rho_at_n{m}": float(expected_rho(m, r1)) for m in at})
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("estimate")
    one.add_argument("--n", type=float, nargs="+", required=True)
    one.add_argument("--rho", type=float, nargs="+", required=True)
    one.add_argument("--targets", type=float, nargs="+", default=[0.7, 0.8, 0.9])
    rep = sub.add_parser("reproduce")
    rep.add_argument("root")
    a = ap.parse_args()
    if a.cmd == "estimate":
        assert len(a.n) == len(a.rho)
        res = plan(a.n, a.rho, targets=tuple(a.targets))
        for k, v in res.items():
            print(f"{k}\t{v:.4f}" if k == "r1" or k.startswith("expected") else f"{k}\t{int(np.ceil(v))}")
        return
    ss = pd.read_csv(f"{a.root}/results/sample_size_stability.csv")
    rows = []
    for (task, model), d in ss.groupby(["task", "model"], sort=False):
        med = d.groupby("n").rho.median()
        r = plan(med.index.values, med.values)
        r.update({"task": task, "model": model, "observed_n": int(med.index.max()), "observed_rho": float(med.iloc[-1])})
        rows.append(r)
    out = pd.DataFrame(rows)
    cols = ["task", "model", "observed_n", "observed_rho", "r1", "n_for_rho_0.7", "n_for_rho_0.8", "n_for_rho_0.9",
            "expected_rho_at_n100", "expected_rho_at_n200", "expected_rho_at_n500"]
    out[cols].to_csv(f"{a.root}/results/sample_size_planner.csv", index=False)
    print(out[cols].round(3).to_string())


if __name__ == "__main__":
    main()
