import numpy as np
import pandas as pd
from bootstrap_engine import load_pool, bootstrap_stream
from testing_methods import naive_peek_pvalue_sequence, mixture_sprt_lambda_sequence, fixed_horizon_ztest

ALPHA = 0.05
MAX_N = 44000
PEEK_EVERY = 1000
N_TRIALS = 300
TAU_VALUES = [0.005, 0.01, 0.02]
METRICS = ["retention_1", "retention_7"]

def run_one_trial(stream_a, stream_b, peek_points, tau):
    cum_a = np.cumsum(stream_a)
    cum_b = np.cumsum(stream_b)
    cum_count_a = cum_a[peek_points - 1]
    cum_count_b = cum_b[peek_points - 1]
    cum_n_a = peek_points
    cum_n_b = peek_points

    _, p_final = fixed_horizon_ztest(cum_count_a[-1], cum_n_a[-1], cum_count_b[-1], cum_n_b[-1])
    fixed_reject = p_final < ALPHA

    pvals = naive_peek_pvalue_sequence(cum_count_a, cum_n_a, cum_count_b, cum_n_b)
    naive_reject = np.any(pvals < ALPHA)
    naive_stop_idx = np.argmax(pvals < ALPHA) if naive_reject else len(peek_points) - 1

    lambdas = mixture_sprt_lambda_sequence(cum_count_a, cum_n_a, cum_count_b, cum_n_b, tau)
    msprt_reject = np.any(lambdas >= 1 / ALPHA)
    msprt_stop_idx = np.argmax(lambdas >= 1 / ALPHA) if msprt_reject else len(peek_points) - 1

    return {
        "fixed_reject": fixed_reject,
        "naive_reject": naive_reject,
        "naive_stop_n": int(peek_points[naive_stop_idx]),
        "msprt_reject": msprt_reject,
        "msprt_stop_n": int(peek_points[msprt_stop_idx]),
    }

def run_scenario(pool_a, pool_b, tau, rng):
    peek_points = np.arange(PEEK_EVERY, MAX_N + 1, PEEK_EVERY)
    results = []
    for _ in range(N_TRIALS):
        stream_a = bootstrap_stream(pool_a, MAX_N, rng)
        stream_b = bootstrap_stream(pool_b, MAX_N, rng)
        results.append(run_one_trial(stream_a, stream_b, peek_points, tau))

    fixed_rate = np.mean([r["fixed_reject"] for r in results])
    naive_rate = np.mean([r["naive_reject"] for r in results])
    msprt_rate = np.mean([r["msprt_reject"] for r in results])
    naive_stops = [r["naive_stop_n"] for r in results if r["naive_reject"]]
    msprt_stops = [r["msprt_stop_n"] for r in results if r["msprt_reject"]]

    return {
        "fixed_rate": fixed_rate,
        "naive_rate": naive_rate,
        "msprt_rate": msprt_rate,
        "naive_avg_stop": np.mean(naive_stops) if naive_stops else None,
        "msprt_avg_stop": np.mean(msprt_stops) if msprt_stops else None,
    }

def main():
    rng = np.random.default_rng(123)
    rows = []

    for metric in METRICS:
        pool_control = load_pool(metric, "gate_30")
        pool_treatment = load_pool(metric, "gate_40")

        for tau in TAU_VALUES:
            null_res = run_scenario(pool_control, pool_control, tau, rng)
            rows.append({"metric": metric, "scenario": "null", "tau": tau, **null_res})

            real_res = run_scenario(pool_control, pool_treatment, tau, rng)
            rows.append({"metric": metric, "scenario": "real", "tau": tau, **real_res})

            print(f"Done: metric={metric} tau={tau}")

    df = pd.DataFrame(rows)
    df.to_csv("data/processed/benchmark_results.csv", index=False)
    print("\nSaved data/processed/benchmark_results.csv")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
