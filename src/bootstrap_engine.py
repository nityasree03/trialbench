import numpy as np

def load_pool(metric, version):
    return np.load(f"data/processed/{metric}_{version}.npy")

def bootstrap_stream(pool, n, rng):
    """Draw n outcomes with replacement from a real outcome pool."""
    idx = rng.integers(0, len(pool), size=n)
    return pool[idx]

def simulate_null_trial(pool, n_per_arm, rng):
    """
    Two synthetic arms drawn from the SAME real pool.
    True effect = 0 by construction. Used to measure false-positive rate.
    """
    arm_a = bootstrap_stream(pool, n_per_arm, rng)
    arm_b = bootstrap_stream(pool, n_per_arm, rng)
    return arm_a, arm_b

def simulate_real_trial(pool_control, pool_treatment, n_per_arm, rng):
    """
    Arms drawn from the real control vs real treatment pools.
    Preserves the real measured effect size. Used to measure power/speed.
    """
    arm_a = bootstrap_stream(pool_control, n_per_arm, rng)
    arm_b = bootstrap_stream(pool_treatment, n_per_arm, rng)
    return arm_a, arm_b

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    pool_30 = load_pool("retention_7", "gate_30")
    pool_40 = load_pool("retention_7", "gate_40")

    a, b = simulate_null_trial(pool_30, 5000, rng)
    print("Null trial check (same pool, should be close to 0):")
    print(f"  arm_a mean={a.mean():.4f}  arm_b mean={b.mean():.4f}  diff={a.mean()-b.mean():.4f}")

    a, b = simulate_real_trial(pool_30, pool_40, 5000, rng)
    print("\nReal trial check (gate_30 vs gate_40, should be close to real effect):")
    print(f"  arm_a mean={a.mean():.4f}  arm_b mean={b.mean():.4f}  diff={a.mean()-b.mean():.4f}")
    print("  (real measured diff was -0.0082 from extract_params.py)")
