import numpy as np
from bootstrap_engine import load_pool, bootstrap_stream
from testing_methods import naive_peek_pvalue_sequence, mixture_sprt_lambda_sequence, fixed_horizon_ztest

ALPHA = 0.05
TAU = 0.01          # prior std on true effect size, for mSPRT
MAX_N = 44000        # max users per arm
PEEK_EVERY = 1000     # check every 250 new users per arm
N_TRIALS = 500       # number of simulated repeated experiments

def run_one_trial(stream_a, stream_b, peek_points):
    cum_a = np.cumsum(stream_a)
    cum_b = np.cumsum(stream_b)
    cum_count_a = cum_a[peek_points - 1]
    cum_count_b = cum_b[peek_points - 1]
    cum_n_a = peek_points
    cum_n_b = peek_points

    # Fixed horizon: single test at the FINAL peek only
    _, p_final = fixed_horizon_ztest(
        cum_count_a[-1], cum_n_a[-1], cum_count_b[-1], cum_n_b[-1]
    )
    fixed_reject = p_final < ALPHA

    # Naive peeking: test at every peek, reject if ANY p < alpha
    pvals = naive_peek_pvalue_sequence(cum_count_a, cum_n_a, cum_count_b, cum_n_b)
    naive_reject = np.any(pvals < ALPHA)
    naive_stop_idx = np.argmax(pvals < ALPHA) if naive_reject else len(peek_points) - 1

    # mSPRT: reject if ANY lambda >= 1/alpha
    lambdas = mixture_sprt_lambda_sequence(cum_count_a, cum_n_a, cum_count_b, cum_n_b, TAU)
    msprt_reject = np.any(lambdas >= 1 / ALPHA)
    msprt_stop_idx = np.argmax(lambdas >= 1 / ALPHA) if msprt_reject else len(peek_points) - 1

    return {
        "fixed_reject": fixed_reject,
        "naive_reject": naive_reject,
        "naive_stop_n": int(peek_points[naive_stop_idx]),
        "msprt_reject": msprt_reject,
        "msprt_stop_n": int(peek_points[msprt_stop_idx]),
    }

def run_scenario(pool_a, pool_b, label):
    rng = np.random.default_rng(123)
    peek_points = np.arange(PEEK_EVERY, MAX_N + 1, PEEK_EVERY)

    results = []
    for _ in range(N_TRIALS):
        stream_a = bootstrap_stream(pool_a, MAX_N, rng)
        stream_b = bootstrap_stream(pool_b, MAX_N, rng)
        results.append(run_one_trial(stream_a, stream_b, peek_points))

    fixed_rate = np.mean([r["fixed_reject"] for r in results])
    naive_rate = np.mean([r["naive_reject"] for r in results])
    msprt_rate = np.mean([r["msprt_reject"] for r in results])
    avg_naive_stop = np.mean([r["naive_stop_n"] for r in results if r["naive_reject"]]) if naive_rate > 0 else None
    avg_msprt_stop = np.mean([r["msprt_stop_n"] for r in results if r["msprt_reject"]]) if msprt_rate > 0 else None

    print(f"\n=== {label} (N_TRIALS={N_TRIALS}) ===")
    print(f"Fixed-horizon reject rate: {fixed_rate:.3f}")
    print(f"Naive peeking reject rate: {naive_rate:.3f}")
    print(f"mSPRT reject rate:         {msprt_rate:.3f}")
    if avg_naive_stop:
        print(f"Naive avg stopping n (when rejected): {avg_naive_stop:.0f}")
    if avg_msprt_stop:
        print(f"mSPRT avg stopping n (when rejected):  {avg_msprt_stop:.0f}")

def main():
    pool_30 = load_pool("retention_7", "gate_30")
    pool_40 = load_pool("retention_7", "gate_40")

    # NULL scenario: both arms from the SAME real pool -> true effect = 0
    run_scenario(pool_30, pool_30, "NULL scenario (true effect = 0)")

    # REAL scenario: arms from the actual gate_30 vs gate_40 pools
    run_scenario(pool_30, pool_40, "REAL scenario (true gate_30 vs gate_40 effect)")

if __name__ == "__main__":
    main()
