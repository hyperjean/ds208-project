"""Stage 4 - VISUALISE. One colour for the point, grey for the context."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import FuncFormatter

THOUSANDS = FuncFormatter(lambda v, _: f"{v:,.0f}")

ACCENT = "#1D4E89"   # the thing we want you to look at
MUTED = "#B8BEC6"    # everything else
INK = "#22262B"
WARN = "#C85A32"     # reserved for the catch / caution


def _style():
    sns.set_theme(style="whitegrid", rc={
        "axes.edgecolor": MUTED, "grid.color": "#E7EAEE", "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def bar_with_ci(summary, label_col, title, highlight=None, xlabel="Mean Total Spent per transaction"):
    """Horizontal bars of mean spend with 95% CI whiskers; axis starts at zero."""
    _style()
    s = summary.sort_values("mean")
    colors = [ACCENT if (highlight and r == highlight) else MUTED for r in s[label_col]]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(s) + 1.6))
    ax.barh(s[label_col].astype(str), s["mean"], color=colors, height=0.62)
    ax.errorbar(s["mean"], np.arange(len(s)), xerr=1.96 * s["se"], fmt="none", ecolor=INK, capsize=3, lw=1)
    for i, (m, hi) in enumerate(zip(s["mean"], s["ci_high"])):
        ax.text(hi + 1.2, i, f"{m:,.1f}", va="center", fontsize=9)
    ax.set_xlim(0, s["ci_high"].max() * 1.12)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


def lever_scorecard_plot(sc):
    """Share of spend variance explained by each lever (eta squared), log-free, zero-based."""
    _style()
    s = sc.sort_values("eta_sq")
    colors = [ACCENT if m else MUTED for m in s["moves_the_till"]]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.barh(s["lever"], s["eta_sq"] * 100, color=colors, height=0.6)
    for i, (v, p) in enumerate(zip(s["eta_sq"] * 100, s["anova_p"])):
        ax.text(v + 0.01, i, f"{v:.2f}%   (p = {p:.3g})", va="center", fontsize=9)
    ax.set_xlim(0, max(s["eta_sq"].max() * 100 * 1.6, 0.6))
    ax.set_title("How much of the variation in spend does each lever explain?", loc="left", fontweight="bold")
    ax.set_xlabel("% of variance in Total Spent explained (blue = statistically detectable)")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


def ticket_distribution(df, by, title):
    """Overlayed ECDFs: if the curves sit on top of each other, the lever does nothing."""
    _style()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    pal = [ACCENT, WARN, "#7A6A58", "#4F8A8B"]
    for color, (k, g) in zip(pal, df.groupby(by)):
        x = np.sort(g["Total Spent"].to_numpy())
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=f"{k} (n={len(x):,})", color=color, lw=1.6)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Total Spent per transaction")
    ax.set_ylabel("Share of transactions at or below")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def month_naive_vs_fair(naive, fair):
    """The catch: same data, two bases. Left = total revenue, right = revenue per covered day."""
    _style()
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, d, col, title, hi in (
        (axes[0], naive, "revenue", "Naive: total revenue by calendar month", WARN),
        (axes[1], fair, "revenue_per_day", "Fair: revenue per covered day", ACCENT),
    ):
        peak = d[col].idxmax()
        colors = [hi if i == peak else MUTED for i in d.index]
        ax.bar(names, d[col], color=colors, width=0.7)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        ax.set_ylim(0, d[col].max() * 1.12)
        ax.yaxis.set_major_formatter(THOUSANDS)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=9)
    axes[0].set_ylabel("Revenue")
    axes[1].set_ylabel("Revenue per day")
    fig.tight_layout()
    return fig


def coverage_plot(cov):
    _style()
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    colors = [WARN if v > cov["days_covered"].median() * 1.05 else MUTED for v in cov["days_covered"]]
    ax.bar(names, cov["days_covered"], color=colors, width=0.7)
    for i, v in enumerate(cov["days_covered"]):
        ax.text(i, v + 1.5, str(v), ha="center", fontsize=9)
    ax.set_title("Days of data we actually have for each calendar month", loc="left", fontweight="bold")
    ax.set_ylim(0, cov["days_covered"].max() * 1.15)
    ax.set_ylabel("Days covered")
    fig.tight_layout()
    return fig


def total_bar(df, title="Total Spent by category (what the till sees)"):
    """Total revenue per category, largest first - the raw 'who earns most' view."""
    _style()
    t = df.groupby("Category")["Total Spent"].sum().sort_values()
    colors = [ACCENT if v == t.max() else MUTED for v in t]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.barh(t.index, t.values, color=colors, height=0.62)
    for i, v in enumerate(t.values):
        ax.text(v + t.max() * 0.01, i, f"{v:,.0f}", va="center", fontsize=9)
    ax.set_xlim(0, t.max() * 1.15)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Total Spent")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


def monthly_revenue_line(df):
    """Revenue per month with the partial last month drawn hollow and labelled."""
    _style()
    m = df.groupby("Month")["Total Spent"].sum()
    last = m.index.max()
    last_days = df.loc[df["Month"] == last, "Transaction Date"].max().day
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(m.index[:-1], m.values[:-1], color=ACCENT, lw=1.8)
    ax.plot(m.index[-2:], m.values[-2:], color=MUTED, lw=1.4, ls="--")
    ax.scatter([last], [m.iloc[-1]], s=60, facecolor="white", edgecolor=WARN, zorder=3)
    ax.annotate(f"{last:%b %Y}: only {last_days} days of data", (last, m.iloc[-1]),
                textcoords="offset points", xytext=(-8, 14), ha="right", fontsize=9, color=WARN)
    for jan in m.index[m.index.month == 1][:-1]:
        ax.scatter([jan], [m[jan]], s=36, color=ACCENT, zorder=3)
    ax.set_ylim(0, m.max() * 1.15)
    ax.yaxis.set_major_formatter(THOUSANDS)
    ax.set_title("Monthly revenue (dots mark each January)", loc="left", fontweight="bold")
    ax.set_ylabel("Revenue")
    fig.tight_layout()
    return fig
