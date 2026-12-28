"""Check the method on simulated experiments where the true answer is known."""

import numpy as np
import pandas as pd

import policies as pol
from hillstrom import ARMS, CONTROL, MENS


def simulate(n, seed, uplift):
    """Past buyers of womenswear buy most; `uplift(df)` sets the email's effect."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "recency": rng.integers(1, 13, n), "history": rng.gamma(2, 120, n),
        "mens": rng.integers(0, 2, n), "womens": rng.integers(0, 2, n),
        "newbie": rng.integers(0, 2, n),
        "zip_code": rng.choice(["Urban", "Rural"], n),
        "channel": rng.choice(["Web", "Phone"], n),
        "arm": pd.Categorical(rng.choice([CONTROL, MENS], n), categories=ARMS),
    })
    df["effect"] = uplift(df)
    p = 0.05 + 0.25 * df["womens"] + df["effect"] * (df["arm"] == MENS)
    df["visit"] = (rng.random(n) < p).astype(int)
    return df


def test_uplift_wins_when_persuadable_customers_are_not_the_likeliest():
    df = simulate(20_000, 1, lambda d: 0.15 * d["mens"] * (1 - d["womens"]))
    d, ranks = pol.cross_fit_ranks(df, MENS, "visit", repeats=2)
    values, gaps = pol.compare_policies(d, ranks, MENS, "visit", 0.25)
    assert pol.clearly_wins(gaps)
    truth = (pol.email_shares(ranks, 0.25)[pol.UPLIFT] * d["effect"]).mean() * 1000
    assert values.loc[pol.UPLIFT, "low"] < truth < values.loc[pol.UPLIFT, "high"]


def test_same_effect_for_everyone_gives_few_false_wins():
    wins = 0
    for seed in range(20):
        df = simulate(4_000, seed, lambda d: 0.05)
        d, ranks = pol.cross_fit_ranks(df, MENS, "visit", repeats=1)
        wins += pol.clearly_wins(pol.compare_policies(d, ranks, MENS, "visit", 0.3)[1])
    assert wins <= 2


def test_interval_covers_the_truth_about_95_percent_of_the_time():
    hits = 0
    for seed in range(400):
        df = simulate(2_000, seed, lambda d: 0.10 * d["mens"])
        chosen = (df["mens"] == 1).to_numpy()
        e = pol.estimate(chosen * pol.effect_signal(df, MENS, "visit"))
        hits += e["low"] < 50 < e["high"]
    assert 0.92 <= hits / 400 <= 0.98


def test_emailing_everyone_makes_all_policies_equal():
    df = simulate(2_000, 3, lambda d: 0.05)
    d, ranks = pol.cross_fit_ranks(df, MENS, "visit", repeats=1)
    values, _ = pol.compare_policies(d, ranks, MENS, "visit", 1.0)
    assert values.drop(pol.NOBODY)["value"].nunique() == 1
    assert (values.loc[pol.NOBODY] == 0).all()


def test_joint_balance_test_spots_a_broken_assignment():
    rng = np.random.default_rng(1000)  # must differ from the seed used for the features
    df = simulate(6_000, 0, lambda d: 0.0)
    df["arm"] = pd.Categorical(rng.choice(ARMS, len(df)), categories=ARMS)
    assert pol.joint_balance_test(df) > 0.01
    df.loc[(df["mens"] == 1) & (rng.random(len(df)) < 0.2), "arm"] = MENS
    assert pol.joint_balance_test(df) < 0.001
