"""Check the fixed-size campaigns against synthetic customer rosters."""
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

import study


def test_capacity_rounds_down_without_float_conversion():
    for n in (0, 1, 3, 9, 10, 99, 101, 32_000, 2**63 + 1):
        for percent in range(101):
            sent = study.contact_count(n, percent)
            assert 0 <= sent <= n
            assert 100 * sent <= percent * n < 100 * (sent + 1)
    for n, percent in ((-1, 25), (100, -1), (7, 101), (4, 12.5), (True, 100)):
        with pytest.raises(ValueError):
            study.contact_count(n, percent)


def test_rank_by_gain_breaks_recipient_and_offer_ties_by_input_order():
    mu = np.array([[5., 7., 7.], [100., 101., 98.], [2., 4., 6.], [4., 5., 6.]])
    offers, order = study.ranked_offers(mu)
    np.testing.assert_array_equal(offers, [1, 1, 2, 2])
    np.testing.assert_array_equal(order, [2, 0, 3, 1])


def test_paired_components_and_intervals_at_matched_capacity():
    # No email wins overall, but the fixed creative in this experiment must be an email.
    train = pd.DataFrame({"segment": study.ARMS, "spend": [12, 8, 4]})
    test = pd.DataFrame({"segment": [study.ARMS[a] for a in [1, 0, 2, 1]],
                         "spend": [6, 3, 7, 2]})
    mu = np.array([[10., 10., 14.], [1., 3., 1.], [6., 8., 6.], [2., 1., 1.]])
    table = study.budget_contrasts(train, test, mu)
    assert table.sent.to_list() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert table.query("percent == 10").total.eq(0).all()
    assert table.query("percent == 100").selection.eq(0).all()
    np.testing.assert_allclose(table.total, table.selection + table.creative)
    half = table.query("percent == 50").set_index("estimator")
    for method, selection, creative, paired in (
        ("DR", -2.5, 4, [10, -2, -1, -1]),
        ("IPW", 0.375, -4.5, [-9, -4.5, 0, -3]),
    ):
        row = half.loc[method]
        se = np.std(paired, ddof=1) / 2
        mean = np.mean(paired)
        radius = NormalDist().inv_cdf(0.995) * se
        assert row.selection == pytest.approx(selection)
        assert row.creative == pytest.approx(creative)
        assert row.total == pytest.approx(mean)
        assert row.se == pytest.approx(se)
        assert row.low == pytest.approx(mean - radius)
        assert row.high == pytest.approx(mean + radius)


def test_split_sensitivity_recovers_original_and_quarter_contrasts():
    rng = np.random.default_rng(71)
    n = 1200
    frame = pd.DataFrame({
        "recency": rng.integers(1, 13, n), "history": rng.exponential(150, n),
        "channel": rng.choice(["Web", "Phone"], n),
        "zip_code": rng.choice(["Rural", "Urban"], n),
        "segment": rng.choice(study.ARMS, n),
        "spend": rng.choice([0, 0, 0, 20, 80], n),
    })
    for field in ("mens", "womens", "newbie"):
        frame[field] = rng.integers(0, 2, n)
    frame["conversion"] = frame.spend.gt(0).astype(int)
    result = study.budget_analysis(frame)
    budgets, splits = result["budgets"], result["splits"]
    assert list(splits.seed) == list(range(study.SEED, study.SEED + 10))
    primary = study.analyze(frame)["contrasts"].query(
        "estimator == 'DR' and policy == 'personalized' and reference == 'train_best'"
    ).iloc[0]
    assert splits.iloc[0].personalized_delta == pytest.approx(primary.difference)
    assert splits.iloc[0].train_best_action == primary.train_best_action
    quarter = budgets.query("estimator == 'DR' and percent == 25").iloc[0]
    assert quarter.sent == 150
    assert splits.iloc[0].quarter_delta == pytest.approx(quarter.total)
