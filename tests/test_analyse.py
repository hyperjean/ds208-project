import numpy as np
import pandas as pd
import pytest

from src.analyse import (dropped_vs_kept, peak_decomposition, peak_month_by_year, price_ladder_shared,
                         calendar_coverage, category_summary, compare_groups, eta_squared,
                         group_summary, kpis, lever_scorecard, monthly_normalised, season_test)
from src.clean import clean
from src.load import load


def _toy():
    dates = pd.date_range("2022-01-01", "2022-03-31")
    df = pd.DataFrame({"Transaction Date": dates, "Total Spent": 100.0, "Category": ["A", "B"] * 45})
    df["Month"] = df["Transaction Date"].dt.to_period("M").dt.to_timestamp()
    df["MonthNum"] = df["Transaction Date"].dt.month
    return df


def test_kpis_add_up():
    k = kpis(_toy())
    assert k["transactions"] == 90 and k["revenue"] == 9000.0


def test_group_summary_ranks_highest_mean_first_with_ci_around_mean():
    df = pd.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "Total Spent": list(range(50)) + list(range(100, 150))})
    s = group_summary(df, "g")
    assert s.loc[0, "g"] == "b" and s.loc[0, "rank"] == 1
    assert (s["ci_low"] < s["mean"]).all() and (s["mean"] < s["ci_high"]).all()


def test_eta_squared_bounds():
    same = [np.array([1.0, 2, 3]), np.array([1.0, 2, 3])]
    split = [np.array([1.0, 1, 1]), np.array([9.0, 9, 9])]
    assert eta_squared(same) == pytest.approx(0.0)
    assert eta_squared(split) == pytest.approx(1.0)


def test_compare_groups_detects_a_real_difference_and_ignores_unknown():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "g": ["x"] * 300 + ["y"] * 300 + ["Unknown"] * 300,
        "Total Spent": np.r_[rng.normal(100, 10, 300), rng.normal(120, 10, 300), rng.normal(0, 1, 300)],
    })
    r = compare_groups(df, "g")
    assert r["groups"] == 2 and r["anova_p"] < 1e-6 and r["welch_p"] < 1e-6


def test_scorecard_uses_bonferroni():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.choice(["p", "q"], 500), "b": rng.choice(["p", "q"], 500),
                       "Total Spent": rng.normal(100, 10, 500)})
    sc = lever_scorecard(df, ["a", "b"])
    assert (sc["alpha_adj"] == 0.025).all()


def test_calendar_coverage_counts_days_per_month():
    cov = calendar_coverage(_toy()).set_index("MonthNum")["days_covered"]
    assert cov.to_dict() == {1: 31, 2: 28, 3: 31}


def test_flat_daily_sales_give_a_flat_fair_view():
    m = monthly_normalised(_toy())
    assert np.allclose(m["revenue_per_day"], 100.0)


@pytest.fixture(scope="module")
def real():
    df, _ = clean(load())
    return df


def test_real_category_means_match_published_table(real):
    s = category_summary(real).set_index("Category")
    assert s.loc["Butchers", "mean"] == pytest.approx(139.1, abs=0.05)
    assert s.loc["Milk Products", "mean"] == pytest.approx(119.0, abs=0.05)
    assert s["n"].sum() == len(real)


def test_real_january_is_overstated_by_the_naive_view(real):
    st = season_test(real, n_perm=500)
    assert st["peak_month"] == 1
    assert st["naive_uplift_pct"] > 3 * st["fair_uplift_pct"]


def test_price_ladder_is_shared_across_categories(real):
    assert price_ladder_shared(real)


def test_dropped_rows_are_not_a_biased_slice():
    raw = load()
    df, _ = clean(raw)
    res = dropped_vs_kept(raw, df)
    assert (res["p_value"] > 0.01).all()


def test_peak_decomposition_and_by_year_shapes(real):
    d = peak_decomposition(real, 1)
    assert d["txn_per_day_uplift_pct"] > d["ticket_uplift_pct"]
    by = peak_month_by_year(real, 1)
    assert by["year"].tolist() == [2022, 2023, 2024, 2025]
    assert by.loc[by["year"] == 2025, "days_in_month"].iloc[0] == 18
