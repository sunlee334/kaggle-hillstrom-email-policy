"""Hillstrom email experiment. Two-week spend in USD per eligible customer.

Each row is treated as an independent customer with probability 1/3 for
each arm. Pointwise intervals cover the original policy comparisons.
The budget analysis adjusts for five contact levels per estimator.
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
    results.update(budget_analysis(frame))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(Path(out_dir) / f"{name}.csv", index=False, float_format="%.9f")
    return results


def contact_count(n, percent):
    """Round a fixed percentage of the eligible roster down to a whole number."""
    if type(n) is not int or type(percent) is not int or n < 0 or not 0 <= percent <= 100:
        raise ValueError("Expected a nonnegative roster size and an integer percent from 0 to 100.")
    return n * percent // 100


def ranked_offers(mu):
    """Rank by expected gain over no contact. Keep input order for tied gains."""
    offers = 1 + np.argmax(mu[:, 1:], axis=1)
    gain = mu[np.arange(len(mu)), offers] - mu[:, 0]
    return offers, np.argsort(-gain, kind="stable")


def budget_contrasts(train, test, mu):
    """Compare recipient selection and offer choice at identical send counts."""
    levels = (10, 25, 50, 75, 100)
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(levels)))
    n = len(test)
    fixed_offer = best_training_email(train)
    offers, order = ranked_offers(mu)
    assigned = pd.Categorical(test.segment, categories=ARMS).codes
    spend = test.spend.to_numpy()
    none = policy_scores(assigned, spend, mu, np.zeros(n, dtype=int))
    fixed = policy_scores(assigned, spend, mu, np.full(n, fixed_offer))
    tailored = policy_scores(assigned, spend, mu, offers)
    rows = []
    for percent in levels:
        sent = contact_count(n, percent)
        selected = np.zeros(n, dtype=bool)
        selected[order[:sent]] = True
        for method in none:
            selection = (selected - sent / n) * (fixed[method] - none[method])
            creative = selected * (tailored[method] - fixed[method])
            paired = estimate(selection + creative)
            total = paired["mean"]
            radius = critical * paired["se"]
            rows.append({
                "percent": percent, "sent": sent, "estimator": method,
                "selection": selection.mean(), "creative": creative.mean(),
                "total": total, "se": paired["se"],
                "low": total - radius, "high": total + radius,
            })
    return pd.DataFrame(rows)


def best_training_email(train):
    means = train.groupby("segment").spend.mean().reindex(ARMS[1:])
    return 1 + np.argmax(means.to_numpy())


def history_actions(train, history, mu):
    """Cross both recipient rankings with both email choices before scoring."""
    sent = contact_count(len(mu), 25)
    fixed = best_training_email(train)
    offers, lift_order = ranked_offers(mu)
    history_order = np.argsort(-history, kind="stable")
    actions = {}
    for name, order in (("history", history_order), ("lift", lift_order)):
        selected = np.zeros(len(mu), dtype=bool)
        selected[order[:sent]] = True
        actions[f"{name}_fixed"] = np.where(selected, fixed, 0)
        actions[f"{name}_personal"] = np.where(selected, offers, 0)
    return actions


def history_contrasts(train, test, mu, seed):
    """Average the effects of changing ranking first and changing email first."""
    actions = history_actions(train, test.history.to_numpy(), mu)
    baseline = actions["history_fixed"]
    proposed = actions["lift_personal"]
    counts = {
        "sent": np.count_nonzero(baseline),
        "overlap": np.count_nonzero((baseline != 0) & (proposed != 0)),
        "changed_actions": np.count_nonzero(baseline != proposed),
    }
    assigned = pd.Categorical(test.segment, categories=ARMS).codes
    spend = test.spend.to_numpy()
    scores = {
        name: policy_scores(assigned, spend, mu, choice)
        for name, choice in actions.items()
    }
    rows = []
    for method, history_fixed in scores["history_fixed"].items():
        history_personal = scores["history_personal"][method]
        lift_fixed = scores["lift_fixed"][method]
        lift_personal = scores["lift_personal"][method]
        ranking = ((lift_fixed - history_fixed) + (lift_personal - history_personal)) / 2
        offer = ((history_personal - history_fixed) + (lift_personal - lift_fixed)) / 2
        gap = estimate(lift_personal - history_fixed)
        rows.append({
            "seed": seed, "estimator": method, **counts,
            "history_fixed": history_fixed.mean(), "history_personal": history_personal.mean(),
            "lift_fixed": lift_fixed.mean(), "lift_personal": lift_personal.mean(),
            "ranking": ranking.mean(), "offer": offer.mean(),
            "delta": gap["mean"], "low": gap["ci_low"], "high": gap["ci_high"],
        })
    return rows


def budget_analysis(frame):
    """Refit ten overlapping half-splits for descriptive sensitivity only."""
    validate(frame)
    splits = []
    history = []
    for seed in range(SEED, SEED + 10):
        train, test = train_test_split(frame, test_size=0.5, random_state=seed)
        mu = predict_revenue(train, test)
        _, comparisons = evaluate(train, test, mu, cost=0.0)
        primary = comparisons.query(
            "policy == 'personalized' and reference == 'train_best' and estimator == 'DR'"
        ).iloc[0]
        table = budget_contrasts(train, test, mu)
        history.extend(history_contrasts(train, test, mu, seed))
        if seed == SEED:
            budgets = table
        quarter = table.query("percent == 25 and estimator == 'DR'").iloc[0]
        splits.append({
            "seed": seed, "train_best_action": primary.train_best_action,
            "personalized_delta": primary.difference, "quarter_delta": quarter.total,
        })
    return {"budgets": budgets, "splits": pd.DataFrame(splits), "history": pd.DataFrame(history)}
