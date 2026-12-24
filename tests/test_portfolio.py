import numpy as np
import pandas as pd
import pytest

from src.model import ChurnModel
from src.portfolio import PORTFOLIO, campaign, capture, interval, rank, score, segments


@pytest.fixture(scope="module")
def portfolio() -> pd.DataFrame:
    return score(pd.read_csv(PORTFOLIO), ChurnModel.load())


def test_capture_counts_real_departures(portfolio):
    ranked = rank(portfolio, "risk")
    curve = capture(ranked)
    expected = ranked["left"].head(100).sum() / ranked["left"].sum()
    assert curve.loc[99, "departures"] == pytest.approx(expected)
    assert curve.iloc[-1][["departures", "revenue"]].tolist() == pytest.approx([1, 1])


def test_ranking_beats_a_random_list(portfolio):
    curve = capture(rank(portfolio, "at_stake"))
    assert curve.loc[len(curve) // 5, "revenue"] > 0.5


def test_file_without_outcome_or_revenue_still_works(portfolio):
    customers = pd.read_csv(PORTFOLIO).drop(columns=["Churn", "MonthlyCharges", "customerID"])
    scored = score(customers, ChurnModel.load())
    np.testing.assert_allclose(scored["risk"], portfolio["risk"])
    assert scored["left"].isna().all()
    assert capture(rank(scored, "risk"))["departures"].iloc[-1] == pytest.approx(1)


def test_campaign_gain_is_the_sum_of_each_call():
    ranked = pd.DataFrame({"at_stake": [50.0, 10.0, 1.0]})
    gain = campaign(ranked, cost=30, success=0.5, months=10)
    assert gain.tolist() == [220, 240, 215]


def test_segments_cover_the_whole_loss(portfolio):
    table = segments(portfolio, ["Contract", "InternetService"])
    assert table["customers"].sum() == len(portfolio)
    assert table["lost_revenue"].sum() == pytest.approx(
        (portfolio["left"] * portfolio["revenue"]).sum()
    )


def test_interval_stays_between_zero_and_one():
    low, high = interval(pd.Series([0.0, 0.5, 1.0]), pd.Series([10, 100, 10]))
    assert (low >= -1e-9).all() and (high <= 1 + 1e-9).all()
    assert low[1] == pytest.approx(0.404, abs=0.001)
