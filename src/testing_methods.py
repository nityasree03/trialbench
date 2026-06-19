import numpy as np
from scipy.stats import norm

def fixed_horizon_ztest(count_a, n_a, count_b, n_b):
    """
    Standard one-shot two-proportion z-test, run ONCE at a pre-set sample size.
    Returns (z_stat, p_value).
    """
    p_a = count_a / n_a
    p_b = count_b / n_b
    p_pool = (count_a + count_b) / (n_a + n_b)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    if se == 0:
        return 0.0, 1.0
    z = (p_b - p_a) / se
    p_value = 2 * (1 - norm.cdf(abs(z)))
    return z, p_value

def naive_peek_pvalue_sequence(cum_count_a, cum_n_a, cum_count_b, cum_n_b):
    """
    Compute the fixed-horizon p-value at EVERY peek point as if it were the
    final look. This is the "naive repeated peeking" malpractice: stop and
    declare a winner the first time p < alpha, ignoring that you've checked
    many times.
    Inputs are arrays of cumulative counts/sample sizes at each peek.
    Returns array of p-values, one per peek.
    """
    pvals = np.zeros(len(cum_n_a))
    for i in range(len(cum_n_a)):
        _, p = fixed_horizon_ztest(cum_count_a[i], cum_n_a[i], cum_count_b[i], cum_n_b[i])
        pvals[i] = p
    return pvals

def mixture_sprt_lambda_sequence(cum_count_a, cum_n_a, cum_count_b, cum_n_b, tau):
    """
    Always-valid sequential test (mixture SPRT), per Johari, Pekelis & Walsh
    (KDD 2017), "Peeking at A/B Tests: Why It Matters and What to Do About It".

    At each peek, we have an estimate of the difference in proportions
    delta_hat = p_b_hat - p_a_hat, with variance V_n estimated from the data.
    Under a N(0, tau^2) mixing prior on the true difference theta, the
    likelihood ratio statistic is:

        Lambda_n = sqrt(V_n / (V_n + tau^2)) *
                   exp( tau^2 * delta_hat^2 / (2 * V_n * (V_n + tau^2)) )

    This Lambda_n is an anytime-valid test statistic: under the null
    (theta = 0), P(exists n: Lambda_n >= 1/alpha) <= alpha, no matter how
    many times you peek. Reject as soon as Lambda_n >= 1/alpha.

    Returns array of Lambda_n values, one per peek.
    """
    lambdas = np.zeros(len(cum_n_a))
    for i in range(len(cum_n_a)):
        n_a, n_b = cum_n_a[i], cum_n_b[i]
        if n_a == 0 or n_b == 0:
            lambdas[i] = 1.0
            continue
        p_a = cum_count_a[i] / n_a
        p_b = cum_count_b[i] / n_b
        delta_hat = p_b - p_a
        p_pool = (cum_count_a[i] + cum_count_b[i]) / (n_a + n_b)
        var_a = p_pool * (1 - p_pool) / n_a
        var_b = p_pool * (1 - p_pool) / n_b
        V_n = var_a + var_b
        if V_n == 0:
            lambdas[i] = 1.0
            continue
        term1 = np.sqrt(V_n / (V_n + tau**2))
        term2 = np.exp((tau**2 * delta_hat**2) / (2 * V_n * (V_n + tau**2)))
        lambdas[i] = term1 * term2
    return lambdas

if __name__ == "__main__":
    # quick sanity check with hand-made numbers
    z, p = fixed_horizon_ztest(190, 1000, 210, 1000)
    print(f"Fixed-horizon check: z={z:.4f} p={p:.4f}")

