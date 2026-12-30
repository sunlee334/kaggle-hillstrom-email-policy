"""Hillstrom email experiment. Two-week spend in USD per eligible customer.

Each row is treated as an independent customer with probability 1/3 for
each arm. Intervals are pointwise and conditional on the learned policy.
"""
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import GammaRegressor, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FILENAME = "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
ARMS = ("No E-Mail", "Mens E-Mail", "Womens E-Mail")
CONSTANTS = ("none", "mens", "womens")
SEED = 20261230
CONTACT_COSTS = (0.01, 0.05, 0.10, 0.25)
PROBABILITY = 1 / 3
Z95 = NormalDist().inv_cdf(0.975)
NUMERIC = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL = ["zip_code", "channel"]


def validate(frame):
    """Reject incomplete arms, malformed revenue and missing covariates."""
    required = NUMERIC + CATEGORICAL + ["segment", "spend", "conversion"]
    if frame[required].isna().any().any() or set(frame.segment) != set(ARMS):
        raise ValueError("All three treatment labels and complete records are required.")
    if not np.isfinite(frame[NUMERIC + ["spend"]]).all().all():
        raise ValueError("Non-finite numeric data.")
    if (frame.spend < 0).any() or (frame.history < 0).any():
        raise ValueError("Spend and history must be nonnegative.")
    if not (frame.conversion == (frame.spend > 0)).all():
        raise ValueError("Positive spend must agree with the purchase indicator.")


def features(frame):
    """Allowlist pre-treatment signals. The history band duplicates history."""
    x = frame[NUMERIC + CATEGORICAL].copy()
    x["history"] = np.log1p(x["history"])
    return x


def split(frame):
    # Index-only randomization, independent of treatment and outcomes.
    return train_test_split(frame, test_size=0.5, random_state=SEED)


def predict_revenue(train, test):
    """Arm-specific purchase probability times spend given a purchase."""
    encoder = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ], sparse_threshold=1.0)
    x = encoder.fit_transform(features(train))
    holdout = encoder.transform(features(test))
    predictions = []
    for label in ARMS:
        take = (train.segment == label).to_numpy()
        amount = train.spend.to_numpy()[take]
        purchased = amount > 0
        if len(np.unique(purchased)) != 2:
            raise ValueError("Both purchasers and non-purchasers required per training arm.")
        purchase = LogisticRegression(C=0.1, max_iter=500, tol=1e-8)
        basket = GammaRegressor(alpha=0.5, max_iter=500, tol=1e-8)
        purchase.fit(x[take], purchased)
        basket.fit(x[take][purchased], amount[purchased])
        predictions.append(purchase.predict_proba(holdout)[:, 1] * basket.predict(holdout))
    mu = np.column_stack(predictions)
    if not np.isfinite(mu).all() or (mu < 0).any():
        raise ValueError("Expected finite nonnegative revenue predictions.")
    return mu


def decisions(train, mu, cost=0.0):
    """Freeze all policies before scoring. First arm wins ties."""
    charges = np.array([0.0, cost, cost])
    means = train.groupby("segment")["spend"].mean().reindex(ARMS).to_numpy()
    actions = {name: np.full(len(mu), i) for i, name in enumerate(CONSTANTS)}
    actions["train_best"] = np.full(len(mu), np.argmax(means - charges))
    actions["personalized"] = np.argmax(mu - charges, axis=1)
    return actions


def policy_scores(assigned, spend, mu, policy, cost=0.0):
    """AIPW and Horvitz-Thompson scores. Charge each intended email once."""
    predicted = mu[np.arange(len(policy)), policy]
    weight = (assigned == policy) / PROBABILITY
    charge = cost * (policy != 0)
    return {
        "DR": predicted + weight * (spend - predicted) - charge,
        "IPW": weight * spend - charge,
    }


def estimate(values):
    """Normal approximation for independent customer scores or paired gaps."""
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("At least two finite observations are required.")
    mean = np.mean(values)
    se = np.std(values, ddof=1) / np.sqrt(len(values))
    return {
        "n": len(values), "mean": mean, "se": se,
        "ci_low": mean - Z95 * se, "ci_high": mean + Z95 * se,
    }


def randomized_arms(frame):
    """Full-sample unadjusted context, independent-arm standard errors."""
    groups = [frame.loc[frame.segment == label, "spend"] for label in ARMS]
    baseline = estimate(groups[0])
    rows = []
    for i, values in enumerate(groups):
        stats = estimate(values)
        gap = stats["mean"] - baseline["mean"]
        row = {
            "arm": CONSTANTS[i], **stats, "buyers": int((values > 0).sum()),
            "conversion_rate": (values > 0).mean(), "difference_vs_none": gap,
        }
        if i:
            radius = Z95 * np.hypot(stats["se"], baseline["se"])
            row.update(gap_ci_low=gap - radius, gap_ci_high=gap + radius)
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(train, test, mu, cost):
    actions = decisions(train, mu, cost)
    assigned = pd.Categorical(test.segment, categories=ARMS).codes
    spend = test.spend.to_numpy()
    scores = {}
    policies = []
    contrasts = []
    best = CONSTANTS[actions["train_best"][0]]
    for name, choice in actions.items():
        scores[name] = policy_scores(assigned, spend, mu, choice, cost)
        for method, values in scores[name].items():
            policies.append({
                "policy": name, "estimator": method, **estimate(values),
                "train_best_action": best, "contact_rate": (choice != 0).mean(),
                "mens_rate": (choice == 1).mean(), "womens_rate": (choice == 2).mean(),
                "assignment_matches": (choice == assigned).sum(),
                "matched_buyers": ((choice == assigned) & (spend > 0)).sum(),
            })
    # Paired differences preserve covariance across actions on the same customer.
    for name, ref in (("personalized", "train_best"), ("personalized", "none"),
                      ("train_best", "none")):
        for method, values in scores[name].items():
            delta = estimate(values - scores[ref][method])
            contrasts.append({
                "policy": name, "reference": ref, "estimator": method,
                "cost_per_email": cost, "train_best_action": best,
                "contact_rate": (actions[name] != 0).mean(),
                "reference_contact_rate": (actions[ref] != 0).mean(),
                "difference": delta.pop("mean"), **delta,
            })
    return pd.DataFrame(policies), pd.DataFrame(contrasts)


def analyze(frame):
    validate(frame)
    train, test = split(frame)
    mu = predict_revenue(train, test)
    policies, contrasts = evaluate(train, test, mu, 0.0)
    # Fixed hypothetical costs, same models. No holdout-based selection.
    sensitivity = pd.concat(
        [evaluate(train, test, mu, c)[1] for c in CONTACT_COSTS], ignore_index=True
    )
    return {
        "arms": randomized_arms(frame),
        "policies": policies,
        "contrasts": contrasts,
        "sensitivity": sensitivity,
    }


def run(data_dir: Path, out_dir: Path):
    """Load the unmodified CSV and save only arm and policy aggregates."""
    frame = pd.read_csv(Path(data_dir) / FILENAME)
    if len(frame) != 64_000:
        raise ValueError("Expected 64,000 rows from the Hillstrom campaign.")
    results = analyze(frame)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(Path(out_dir) / f"{name}.csv", index=False, float_format="%.9f")
    return results
