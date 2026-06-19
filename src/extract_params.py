import json
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportions_ztest

def real_test(df, metric):
    a = df.loc[df.version == "gate_30", metric].astype(int)
    b = df.loc[df.version == "gate_40", metric].astype(int)
    count = np.array([a.sum(), b.sum()])
    nobs = np.array([len(a), len(b)])
    stat, pval = proportions_ztest(count, nobs)
    return {
        "p_gate_30": float(a.mean()),
        "p_gate_40": float(b.mean()),
        "n_gate_30": int(len(a)),
        "n_gate_40": int(len(b)),
        "abs_effect": float(b.mean() - a.mean()),
        "rel_effect": float((b.mean() - a.mean()) / a.mean()),
        "z_stat": float(stat),
        "p_value": float(pval),
    }

def main():
    df = pd.read_csv("data/raw/cookie_cats.csv")

    params = {
        "retention_1": real_test(df, "retention_1"),
        "retention_7": real_test(df, "retention_7"),
        "n_total": int(len(df)),
    }

    with open("data/processed/real_params.json", "w") as f:
        json.dump(params, f, indent=2)

    print(json.dumps(params, indent=2))

    # Save raw 0/1 outcome arrays per group for bootstrap resampling later
    for metric in ["retention_1", "retention_7"]:
        for version in ["gate_30", "gate_40"]:
            arr = df.loc[df.version == version, metric].astype(int).to_numpy()
            np.save(f"data/processed/{metric}_{version}.npy", arr)
            print(f"saved data/processed/{metric}_{version}.npy shape={arr.shape}")

if __name__ == "__main__":
    main()
