"""Balance checks, average effects, and the comparison of targeting policies."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hillstrom import ARMS, CATEGORICAL, CONTROL, FEATURES, NUMERIC

NOBODY = "Nobody"
RANDOM = "Random group"
BUYERS = "Likeliest buyers"
UPLIFT = "Highest predicted uplift"
POLICIES = [NOBODY, RANDOM, BUYERS, UPLIFT]
Z95 = stats.norm.ppf(0.975)


# --- Balance -----------------------------------------------------------------

def balance_table(df):
    """Group means and standardized mean differences (SMD) against no email."""
    X = pd.get_dummies(df[FEATURES], columns=CATEGORICAL, dtype=float)
    mean = X.groupby(df["arm"], observed=True).mean().T
    var = X.groupby(df["arm"], observed=True).var().T
    for arm in ARMS[1:]:
        pooled_sd = np.sqrt((var[arm] + var[CONTROL]) / 2)
        mean[f"SMD: {arm}"] = (mean[arm] - mean[CONTROL]) / pooled_sd
    mean.columns.name = None
    return mean


def group_size_test(df):
    """Chi-square p-value for the intended equal three-way split."""
    return stats.chisquare(df["arm"].value_counts()).pvalue


def joint_balance_test(df):
    """Do the groups differ on the customer features taken together?

    Sums each group's squared distance from the overall average customer,
    allowing for correlated features. Under random assignment this follows a
    chi-square distribution in large samples. Returns the p-value.
    """
    X = pd.get_dummies(df[FEATURES], columns=CATEGORICAL, drop_first=True, dtype=float)
    inverse_cov = np.linalg.inv(np.cov(X.to_numpy(), rowvar=False))
    gap = (X.groupby(df["arm"], observed=True).mean() - X.mean()).to_numpy()
    sizes = df["arm"].value_counts(sort=False).to_numpy()
    statistic = (sizes * np.einsum("ij,jk,ik->i", gap, inverse_cov, gap)).sum()
    return stats.chi2.sf(statistic, X.shape[1] * (len(ARMS) - 1))


# --- Average effects ---------------------------------------------------------

def average_effect(treated, control):
    """Difference in means with a 95% Welch confidence interval."""
    test = stats.ttest_ind(treated, control, equal_var=False)
    ci = test.confidence_interval(0.95)
    return {
        "control mean": np.mean(control),
        "email mean": np.mean(treated),
        "effect": np.mean(treated) - np.mean(control),
        "low": ci.low,
        "high": ci.high,
        "p": test.pvalue,
    }


# --- Policies ----------------------------------------------------------------

def make_model(kind="logistic"):
    encode = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(sparse_output=False), CATEGORICAL),
    ])
    if kind == "logistic":
        return make_pipeline(encode, LogisticRegression(max_iter=1000))
    if kind == "boosting":
        return make_pipeline(encode, HistGradientBoostingClassifier(
            max_iter=60, learning_rate=0.05, max_leaf_nodes=8,
            min_samples_leaf=200, random_state=0))
    raise ValueError(kind)


def cross_fit_ranks(df, email, target, kind="logistic", repeats=10, folds=5, seed=0):
    """Rank every customer using models that never saw that customer.

    Two models are fitted per fold: one on emailed customers and one on
    customers who got no email. For each held-out customer:

      buyers score = P(target | emailed)
      uplift score = P(target | emailed) - P(target | not emailed)

    Ranks run from 0 (first to be emailed) to 1, are computed within the
    held-out fold, and have shape (repeats, customers). Repeating the split
    stops the answer depending on one lucky division of the data.

    Returns the two-arm data and a dict of ranks.
    """
    d = df[df["arm"].isin([email, CONTROL])].reset_index(drop=True)
    t = (d["arm"] == email).to_numpy()
    y = d[target].to_numpy()
    ranks = {BUYERS: np.empty((repeats, len(d))), UPLIFT: np.empty((repeats, len(d))),
             "control-only": np.empty((repeats, len(d)))}
    rng = np.random.default_rng(seed)
    for r in range(repeats):
        # Stratify on group and outcome, because purchases are rare.
        splitter = StratifiedKFold(folds, shuffle=True, random_state=seed + r)
        for train, test in splitter.split(d, 2 * t + y):
            on, off = train[t[train]], train[~t[train]]
            p1 = make_model(kind).fit(d.loc[on, FEATURES], y[on])
            p0 = make_model(kind).fit(d.loc[off, FEATURES], y[off])
            p1 = p1.predict_proba(d.loc[test, FEATURES])[:, 1]
            p0 = p0.predict_proba(d.loc[test, FEATURES])[:, 1]
            scores = {BUYERS: p1, UPLIFT: p1 - p0, "control-only": p0}
            for name, score in scores.items():
                # Identical customers tie, so break ties at random.
                order = np.lexsort((rng.random(len(test)), -score))
                ranks[name][r, test[order]] = np.arange(len(test)) / len(test)
    return d, ranks


def effect_signal(d, email, outcome):
    """A per-customer number whose average, over any group chosen without
    looking at outcomes, is an unbiased estimate of the email's effect there.

    We never see one customer both with and without the email. Assignment was
    a coin flip within each pair of groups, so counting emailed outcomes as +2
    and other outcomes as -2 is right on average. Subtracting the overall mean
    first does not change that, and reduces noise.
    """
    y = d[outcome].to_numpy(dtype=float)
    sign = np.where(d["arm"] == email, 1.0, -1.0)
    return 2 * sign * (y - y.mean())


def email_shares(ranks, budget):
    """Share of repeats in which each policy emails each customer."""
    n = next(iter(ranks.values())).shape[1]
    shares = {NOBODY: np.zeros(n), RANDOM: np.full(n, budget)}
    for name, rank in ranks.items():
        shares[name] = (rank < budget).mean(axis=0)
    return shares


def estimate(values):
    """Mean and 95% interval, per 1,000 customers in the list."""
    mean = values.mean() * 1000
    half = Z95 * values.std(ddof=1) / np.sqrt(len(values)) * 1000
    return {"value": mean, "low": mean - half, "high": mean + half}


def compare_policies(d, ranks, email, outcome, budget):
    """Extra outcomes caused by each policy, and uplift minus each rival.

    The random group is its exact expected value, not one random draw. The
    differences use the same customers on both sides, so their intervals are
    the ones to read, not the overlap between two policies' intervals.
    """
    signal = effect_signal(d, email, outcome)
    shares = email_shares(ranks, budget)
    values = pd.DataFrame({p: estimate(shares[p] * signal) for p in POLICIES}).T
    gaps = pd.DataFrame({
        f"Uplift minus {p.lower()}": estimate((shares[UPLIFT] - shares[p]) * signal)
        for p in [RANDOM, BUYERS]
    }).T
    return values, gaps


def clearly_wins(gaps):
    """The project's rule: uplift must beat both rivals with 95% intervals above 0."""
    return bool((gaps["low"] > 0).all())
