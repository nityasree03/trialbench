# TrialBench: Does Peeking at Your A/B Test Actually Break It?

A benchmark that measures, with real product data, how badly "naive peeking"
(checking your A/B test repeatedly and stopping the moment p < 0.05) inflates
false positives — and how a proper always-valid sequential test (mSPRT) fixes it,
at the cost of statistical power.

## The business pitch

Teams that peek at A/B test dashboards and ship the moment they see a "win"
are not running a 5%-significance test. They're running something closer to
a 30%-significance test, without realizing it. This means a meaningful chunk
of "winning" features that get shipped are actually noise — and you find out
months later when the metric quietly regresses. This project quantifies that
gap using a real, completed mobile game A/B test, and shows what a rigorous
always-valid alternative (mSPRT) buys you and what it costs you.

## What's real and what's simulated (read this first)

**Real:**
- The dataset: [Cookie Cats Mobile Games A/B Test](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing),
  ~90,189 real players, randomly assigned to `gate_30` (control) or `gate_40`
  (treatment) — a real experiment King/the original analysts ran on whether
  moving a progression gate from level 30 to level 40 hurts retention.
- The baseline retention rates, the measured effect sizes, and the
  significance test on the full dataset (`data/processed/real_params.json`)
  are computed directly from real recorded per-user outcomes. The real
  finding: gate_40 significantly *reduced* 7-day retention
  (19.02% -> 18.20%, p = 0.0015) — the actual reason this feature was not shipped.

**Simulated, on top of real data:**
- We do NOT have access to thousands of repeated independent live A/B tests
  with a known ground truth — no one does, that data doesn't exist publicly.
  To benchmark how methods behave *across many repeated trials*, we
  bootstrap-resample (with replacement) from the real per-user 0/1 outcome
  pools recorded in the dataset. This preserves the real outcome
  distribution and real effect size while letting us generate as many
  "repeated experiments" as we need.
- Two scenarios are simulated this way:
  - **Null scenario**: both arms resampled from the SAME real pool, so the
    true effect is exactly zero by construction. Used to measure false-positive rate.
  - **Real-effect scenario**: arms resampled from the real gate_30 vs
    gate_40 pools respectively, preserving the real measured effect. Used
    to measure power and stopping speed.
- We did not run real live, repeated traffic experiments. Every "trial" in
  the benchmark grid is a bootstrap draw from real recorded outcomes, not
  a new live test.

## Methods compared

1. **Fixed-horizon z-test**: the textbook-correct approach — pick your
   sample size in advance, test once, never peek. The actual false-positive
   rate matches the nominal alpha.
2. **Naive peeking**: test at every checkpoint, stop and declare a winner
   the first time p < 0.05. This is what most teams without statistical
   tooling actually do.
3. **mSPRT (mixture Sequential Probability Ratio Test)**: an always-valid
   sequential test (Johari, Pekelis & Walsh, KDD 2017) that lets you peek
   as often as you like while keeping the false-positive rate bounded by
   alpha at every peek, at the cost of reduced power compared to a single
   well-timed fixed-horizon test.

## Key results (n=300 trials per cell, see `data/processed/benchmark_results.csv`)

| Scenario | Fixed-horizon FP/power | Naive peeking | mSPRT |
|---|---|---|---|
| Null (true effect = 0), retention_7 | ~5-8% (correct) | ~30-36% (broken) | ~1-2% (controlled) |
| Real effect, retention_7 | ~85-90% power | not trustworthy (contaminated by FP inflation) | ~56-62% power |

Naive peeking's false-positive rate is roughly 6-7x the nominal alpha,
*on real data*, regardless of the mSPRT tuning parameter tau (which doesn't
affect naive peeking at all — a useful sanity check that this inflation is
structural, not a fluke of one parameter choice).

## Repo structure## Limitations

- This is one dataset (one app, one feature type). The qualitative finding
  (peeking inflates false positives) is a known, well-established result;
  the exact inflation magnitude here is specific to this data's variance
  and checkpoint frequency.
- mSPRT's power depends on tau (the assumed effect size prior); we test
  a small grid of tau values rather than every possible value.
- Bootstrap resampling assumes user outcomes in the real dataset are
  independent and exchangeable, which is a reasonable but not literally
  exact assumption for real product usage data.
