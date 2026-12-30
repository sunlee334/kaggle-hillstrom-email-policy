"""Compare past spending and predicted gain at a fixed contact budget."""
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

import study


@pytest.fixture
def campaign():
    train = pd.DataFrame({"segment": study.ARMS, "spend": [12, 8, 4]})
    test = pd.DataFrame({
        "history": [10, 9, 9, 8, 7, 6, 5, 4],
        "segment": [study.ARMS[i] for i in [1, 0, 2, 1, 0, 0, 0, 0]],
        "spend": [6, 3, 7, 2, 0, 0, 0, 0],
        "conversion": [1, 1, 1, 1, 0, 0, 0, 0],
    }, index=range(8, 0, -1))
    mu = np.array([[10., 10., 14.], [1., 3., 1.], [6., 8., 12.], [2., 6., 6.]]
                  + [[0., 0., 0.]] * 4)
    return train, test, mu


def test_both_rankings_keep_input_order_at_tied_cutoffs(campaign):
    train, test, mu = campaign
    train = train.assign(spend=[12, 8, 9])
    actions = study.history_actions(train, test.history.to_numpy()[::-1], mu[::-1])
    expected = {
        "history_fixed": [0, 2, 0, 2], "history_personal": [0, 2, 0, 2],
        "lift_fixed": [2, 2, 0, 0], "lift_personal": [1, 2, 0, 0],
    }
    for name, last_four in expected.items():
        np.testing.assert_array_equal(actions[name], [0] * 4 + last_four)


def test_holdout_assignments_and_purchases_only_change_scores(campaign):
    train, test, mu = campaign
    changed = test.assign(segment=study.ARMS[2], spend=2 ** np.arange(8), conversion=1)
    original = pd.DataFrame(study.history_contrasts(train, test, mu, study.SEED))
    altered = pd.DataFrame(study.history_contrasts(train, changed, mu, study.SEED))
    counts = ["sent", "overlap", "changed_actions"]
    pd.testing.assert_frame_equal(original[counts], altered[counts])
    assert (original.delta != altered.delta).all()
    ipw = altered.set_index("estimator").loc["IPW"]
    assert ipw.history_fixed == ipw.lift_fixed == 0
    assert ipw.history_personal == 3 / 8
    assert ipw.lift_personal == 3 * (1 + 4) / 8


def test_paired_gap_and_two_order_contributions_per_eligible_customer(campaign):
    train, test, mu = campaign
    table = pd.DataFrame(study.history_contrasts(train, test, mu, study.SEED))
    assert table.seed.tolist() == [study.SEED, study.SEED]
    assert table.sent.eq(2).all()
    assert table.overlap.eq(1).all()
    assert table.changed_actions.eq(3).all()
    table = table.set_index("estimator")
    for method, totals, ranking, offer, gaps in (
        ("DR", [9, 25, 15, 20], 0.5, 10.5, [16, 4, -9]),
        ("IPW", [18, 0, 27, 30], 19.5, -7.5, [-18, 9, 21]),
    ):
        row = table.loc[method]
        policies = ["history_fixed", "history_personal", "lift_fixed", "lift_personal"]
        np.testing.assert_allclose(row[policies], np.array(totals) / 8)
        assert row.ranking == pytest.approx(ranking / 8)
        assert row.offer == pytest.approx(offer / 8)
        assert row.ranking + row.offer == pytest.approx(row.delta)
        paired = gaps + [0] * 5
        mean = np.mean(paired)
        radius = NormalDist().inv_cdf(0.975) * np.std(paired, ddof=1) / np.sqrt(8)
        assert row.delta == pytest.approx(mean)
        assert row.low == pytest.approx(mean - radius)
        assert row.high == pytest.approx(mean + radius)


def test_history_table_covers_both_estimators_in_every_split():
    frame = pd.DataFrame({
        "recency": 1, "history": 20, "channel": "Web", "zip_code": "Rural",
        "mens": 0, "womens": 0, "newbie": 0, "segment": list(study.ARMS) * 82,
        "spend": [0, 0, 0, 20, 40, 10] * 41,
    })
    frame["conversion"] = frame.spend.gt(0).astype(int)
    table = study.budget_analysis(frame)["history"]
    assert table.seed.tolist() == np.repeat(np.arange(study.SEED, study.SEED + 10), 2).tolist()
    assert table.estimator.tolist() == ["DR", "IPW"] * 10
    assert table.sent.eq(30).all()
    assert table.overlap.eq(30).all()
    assert table.ranking.eq(0).all()
    np.testing.assert_allclose(table.delta, table.offer)
