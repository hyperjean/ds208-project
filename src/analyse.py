"""Stage 3 - ANALYSE. One set of functions so every number is computed the same way."""
import warnings

import numpy as np
import pandas as pd
from scipy import stats

T = "Total Spent"
Z95 = 1.959963984540054


def kpis(df: pd.DataFrame) -> dict:
    """Headline numbers for the whole dataset."""
    return {
        "transactions": len(df),
        "revenue": float(df[T].sum()),
        "mean_ticket": float(df[T].mean()),
        "median_ticket": float(df[T].median()),
        "first_date": df["Transaction Date"].min(),
        "last_date": df["Transaction Date"].max(),
    }


def group_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """n, mean, median, std, 95% CI (CLT) and rank of mean spend per group."""
    g = df.groupby(by)[T].agg(n="count", mean="mean", median="median", std="std").reset_index()
    g["se"] = g["std"] / np.sqrt(g["n"])
    g["ci_low"] = g["mean"] - Z95 * g["se"]
    g["ci_high"] = g["mean"] + Z95 * g["se"]
    g["rank"] = g["mean"].rank(ascending=False, method="min").astype(int)
    return g.sort_values("rank").reset_index(drop=True)


def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    return group_summary(df, "Category")


def eta_squared(groups) -> float:
    """Share of the variance in spend explained by group membership (0 = none, 1 = all)."""
    allv = np.concatenate(groups)
    grand = allv.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((allv - grand) ** 2).sum()
    return float(ss_between / ss_total)


def compare_groups(df: pd.DataFrame, by: str, exclude=("Unknown",)) -> dict:
    """Does `by` change Total Spent? ANOVA + Kruskal-Wallis (+ Welch t for two groups)."""
    d = df[~df[by].astype(str).isin(exclude)]
    groups = [x[T].to_numpy() for _, x in d.groupby(by)]
    out = {
        "lever": by,
        "groups": len(groups),
        "anova_p": float(stats.f_oneway(*groups).pvalue),
        "kruskal_p": float(stats.kruskal(*groups).pvalue),
        "eta_sq": eta_squared(groups),
        "spread": float(d.groupby(by)[T].mean().max() - d.groupby(by)[T].mean().min()),
    }
    if len(groups) == 2:
        out["welch_p"] = float(stats.ttest_ind(*groups, equal_var=False).pvalue)
    return out


def lever_scorecard(df: pd.DataFrame, levers, alpha=0.05) -> pd.DataFrame:
    """One row per lever with a Bonferroni-corrected verdict."""
    rows = [compare_groups(df, lv) for lv in levers]
    sc = pd.DataFrame(rows)
    sc["alpha_adj"] = alpha / len(sc)
    sc["moves_the_till"] = sc["anova_p"] < sc["alpha_adj"]
    sc["verdict"] = np.where(
        ~sc["moves_the_till"], "No detectable effect",
        np.where(sc["eta_sq"] < 0.01, "Real but tiny", "Meaningful"),
    )
    return sc


def pairwise_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Tukey HSD p-values between every pair of categories."""
    names, groups = zip(*[(k, x[T].to_numpy()) for k, x in df.groupby("Category")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # scipy's studentized-range quadrature is noisy, results are fine
        res = stats.tukey_hsd(*groups)
    p = pd.DataFrame(res.pvalue, index=names, columns=names)
    return p


def complete_month_mask(df: pd.DataFrame) -> pd.Series:
    """True for rows in months fully covered by the data window.

    The last month is partial when the final date is before month-end; the first month
    is partial when the first date is after the 1st.
    """
    first, last = df["Transaction Date"].min(), df["Transaction Date"].max()
    start_ok = first.normalize() == first.to_period("M").to_timestamp()
    end_ok = last.normalize() == (last.to_period("M").to_timestamp() + pd.offsets.MonthEnd(0))
    m = pd.Series(True, index=df.index)
    if not start_ok:
        m &= df["Month"] != first.to_period("M").to_timestamp()
    if not end_ok:
        m &= df["Month"] != last.to_period("M").to_timestamp()
    return m


def calendar_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """How many days of each calendar month the data window actually covers."""
    days = pd.date_range(df["Transaction Date"].min(), df["Transaction Date"].max(), freq="D")
    cov = pd.Series(days.month).value_counts().sort_index()
    return cov.rename_axis("MonthNum").reset_index(name="days_covered")


def monthly_naive(df: pd.DataFrame) -> pd.DataFrame:
    """The tempting view: total revenue per calendar month, summed across all years."""
    g = df.groupby("MonthNum")[T].agg(revenue="sum", n="count", mean_ticket="mean").reset_index()
    return g.merge(calendar_coverage(df), on="MonthNum")


def monthly_normalised(df: pd.DataFrame) -> pd.DataFrame:
    """Fair view: revenue per covered day, so every calendar month is compared like for like."""
    g = monthly_naive(df)
    g["revenue_per_day"] = g["revenue"] / g["days_covered"]
    g["txn_per_day"] = g["n"] / g["days_covered"]
    return g


def daily_revenue(df: pd.DataFrame) -> pd.Series:
    """Revenue per calendar day over the full window (days with no sales count as 0)."""
    d = df.groupby("Transaction Date")[T].sum()
    full = pd.date_range(d.index.min(), d.index.max(), freq="D")
    return d.reindex(full, fill_value=0.0)


def season_test(df: pd.DataFrame, n_perm: int = 5000, seed: int = 0) -> dict:
    """Is any calendar month genuinely busier once coverage is equalised?

    Works on daily revenue so every month is compared per day. The permutation test asks:
    if month labels were random, how often would the *best* month look this good? That
    answers the selection problem of picking a winner out of 12.
    """
    daily = daily_revenue(df)
    month = daily.index.month.to_numpy()
    per_month = daily.groupby(month).mean()
    peak = int(per_month.idxmax())
    rest_median = float(per_month.drop(peak).median())

    rng = np.random.default_rng(seed)
    vals = daily.to_numpy()
    obs = per_month.max()
    hits = 0
    for _ in range(n_perm):
        p = rng.permutation(vals)
        sums = np.bincount(month, weights=p, minlength=13)[1:]
        cnts = np.bincount(month, minlength=13)[1:]
        hits += (sums / cnts).max() >= obs

    peak_vs_rest = stats.mannwhitneyu(daily[month == peak], daily[month != peak]).pvalue
    ticket_groups = [x[T].to_numpy() for _, x in df.groupby("MonthNum")]
    naive = monthly_naive(df).set_index("MonthNum")["revenue"]
    return {
        "peak_month": peak,
        "naive_uplift_pct": float(100 * (naive[peak] / naive.drop(peak).median() - 1)),
        "fair_uplift_pct": float(100 * (per_month[peak] / rest_median - 1)),
        "peak_vs_rest_p": float(peak_vs_rest),
        "perm_p_best_of_12": float((hits + 1) / (n_perm + 1)),
        "ticket_anova_p": float(stats.f_oneway(*ticket_groups).pvalue),
        "ticket_eta_sq": eta_squared(ticket_groups),
    }


def dropped_vs_kept(raw: pd.DataFrame, cleaned: pd.DataFrame, cols=("Category", "Location", "Payment Method")) -> pd.DataFrame:
    """Were the dropped rows a random slice? Chi-square of each column's mix, dropped vs kept.

    A small p-value would mean dropping rows biased the sample.
    """
    gone = ~raw["Transaction ID"].isin(cleaned["Transaction ID"])
    rows = []
    for c in cols:
        tab = pd.crosstab(raw[c].astype("string").str.strip(), gone)
        chi2, p, _, _ = stats.chi2_contingency(tab)
        rows.append({"column": c, "chi2": chi2, "p_value": p})
    year = pd.to_datetime(raw["Transaction Date"], errors="coerce").dt.year
    chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(year, gone))
    rows.append({"column": "Year", "chi2": chi2, "p_value": p})
    return pd.DataFrame(rows)


def price_ladder_shared(df: pd.DataFrame) -> bool:
    """True if the same item number carries the same price in every category."""
    num = df["Item"].str.extract(r"Item_(\d+)_")[0].astype(int)
    return bool((df.assign(n=num).groupby("n")["Price Per Unit"].nunique() == 1).all())


def peak_month_by_year(df: pd.DataFrame, month: int) -> pd.DataFrame:
    """Daily revenue in `month` vs the other months of the same year (years with both)."""
    daily = daily_revenue(df)
    out = []
    for y in sorted(set(daily.index.year)):
        d = daily[daily.index.year == y]
        in_m, rest = d[d.index.month == month], d[d.index.month != month]
        out.append({
            "year": y,
            "days_in_month": len(in_m),
            "month_per_day": in_m.mean(),
            "rest_per_day": rest.mean() if len(rest) else np.nan,
        })
    r = pd.DataFrame(out)
    r["uplift_pct"] = 100 * (r["month_per_day"] / r["rest_per_day"] - 1)
    return r


def peak_decomposition(df: pd.DataFrame, month: int) -> dict:
    """Split the peak month's uplift into more transactions per day vs bigger tickets."""
    m = monthly_normalised(df).set_index("MonthNum")
    rest = m.drop(month)
    return {
        "txn_per_day_uplift_pct": float(100 * (m.loc[month, "txn_per_day"] / rest["txn_per_day"].median() - 1)),
        "ticket_uplift_pct": float(100 * (m.loc[month, "mean_ticket"] / rest["mean_ticket"].median() - 1)),
    }
