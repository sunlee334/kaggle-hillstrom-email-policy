"""Synthetic fixtures only. The original customer records stay outside git."""

import numpy as np
import pandas as pd
import pytest

import study


def sample():
    rng = np.random.default_rng(37)
    n = 1_200
    data = pd.DataFrame({
        "recency": rng.integers(1, 13, n),
        "history": rng.exponential(150, n),
        "channel": rng.choice(["Web", "Phone"], n),
        "zip_code": rng.choice(["Rural", "Urban"], n),
        "segment": rng.choice(study.ARMS, n),
        "spend": rng.choice([0, 0, 0, 20, 80], n),
    })
    for name in ("mens", "womens", "newbie", "visit"):
        data[name] = rng.integers(0, 2, n)
    data["conversion"] = (data.spend > 0).astype(int)
    return data


def test_only_pre_assignment_features():
    data = sample()
    changed = data.assign(segment="No E-Mail", spend=9999, conversion=0, visit=1)
    pd.testing.assert_frame_equal(study.features(data), study.features(changed))
    assert not {"segment", "spend", "conversion", "visit"} & set(study.features(data))


def test_holdout_outcomes_do_not_change_policy_or_training_rows():
    data = sample()
    train, test = study.split(data)
    assert not set(train.index) & set(test.index)
    assert len(test) == len(train) == 600
    altered = data.copy()
    altered.loc[test.index, ["visit", "conversion", "spend"]] = [1, 1, 50_000]
    altered_train, altered_test = study.split(altered)
    pd.testing.assert_frame_equal(train, altered_train)
    mu1 = study.predict_revenue(train, test)
    mu2 = study.predict_revenue(altered_train, altered_test)
    assert np.all(np.isfinite(mu1) & (mu1 >= 0))
    np.testing.assert_allclose(mu1, mu2)
    orig = study.decisions(train, mu1)
    other = study.decisions(altered_train, mu2)
    for policy in orig:
        np.testing.assert_array_equal(orig[policy], other[policy])


def test_paired_dr_ipw_and_costs_by_hand():
    # Treatments 0, 1, 2 mean none, men's and women's creative.
    a = np.array([0, 1, 2, 1])
    y = np.array([0, 8, 3, 4])
    mu = np.array([[1.0, 2.0, 3.0]] * 4)
    personalized = np.array([1, 1, 2, 0])
    base = np.zeros(4, dtype=int)
    scores = study.policy_scores(a, y, mu, personalized)
    baseline = study.policy_scores(a, y, mu, base)
    np.testing.assert_allclose(scores["DR"], [2, 20, 3, 1])
    np.testing.assert_allclose(scores["IPW"], [0, 24, 9, 0])
    np.testing.assert_allclose(baseline["DR"], [-2, 1, 1, 1])
    gap = scores["DR"] - baseline["DR"]
    paired = study.estimate(gap)
    assert paired["mean"] == pytest.approx(6.25)
    assert paired["se"] == pytest.approx(np.std([4, 19, 2, 0], ddof=1) / 2)
    for estimator, adjusted in study.policy_scores(a, y, mu, personalized, 0.5).items():
        np.testing.assert_allclose(scores[estimator] - adjusted, [0.5, 0.5, 0.5, 0])


def test_cost_can_switch_both_policies_and_ties_favor_no_contact():
    train = pd.DataFrame({"segment": study.ARMS, "spend": [0.25, 0.50, 0.25]})
    mu = np.array([[0.25, 0.50, 0.25], [0.25, 0.25, 1.00]])
    np.testing.assert_array_equal(study.decisions(train, mu)["train_best"], [1, 1])
    costly = study.decisions(train, mu, 0.25)
    np.testing.assert_array_equal(costly["train_best"], [0, 0])
    np.testing.assert_array_equal(costly["personalized"], [0, 2])


def test_input_checks_and_aggregate_contract():
    data = sample()
    with pytest.raises(ValueError):
        study.validate(data.assign(segment="unrecognized"))
    with pytest.raises(ValueError):
        study.validate(data.assign(spend=-1))
    results = study.analyze(data)
    assert set(results) == {"arms", "policies", "contrasts", "sensitivity"}
    for table in results.values():
        assert len(table) < 50
        assert "history" not in table
    primary = results["contrasts"].query(
        "estimator == 'DR' and policy == 'personalized' and reference == 'train_best'"
    )
    assert len(primary) == 1
    assert primary.iloc[0].n == 600
    assert primary.iloc[0].ci_low <= primary.iloc[0].difference <= primary.iloc[0].ci_high


def test_scores_average_to_policy_value_over_all_assignments():
    # Enumerate the experiment's three equally probable assignments for
    # a single covariate profile. Even deliberately poor predictions work.
    observed = np.array([2.0, 7.0, 3.0])
    mu = np.tile([30.0, 20.0, 10.0], (3, 1))
    for choice, value in enumerate(observed):
        target = value - 0.25 * (choice != 0)
        for scores in study.policy_scores(
            np.arange(3), observed, mu, np.full(3, choice), cost=0.25
        ).values():
            assert np.mean(scores) == pytest.approx(target)


def test_contrasts_use_training_best_and_paired_covariance():
    train = pd.DataFrame({"segment": study.ARMS, "spend": [1, 5, 2]})
    # Evaluation favors women's, training selected men's. Personalized and
    # men's scores coincide on all but the final customer.
    test = pd.DataFrame({"segment": [*study.ARMS, study.ARMS[2]], "spend": [2, 2, 7, 5]})
    mu = np.array([[1, 3, 2]] * 3 + [[1, 2, 4]])
    _, comparisons = study.evaluate(train, test, mu, cost=0)
    row = comparisons.query(
        "policy == 'personalized' and reference == 'train_best' and estimator == 'DR'"
    ).iloc[0]
    assert row.train_best_action == "mens"
    assert row.difference == pytest.approx(1.25)  # paired gaps = [0, 0, 0, 5]
    assert row.se == pytest.approx(1.25)
