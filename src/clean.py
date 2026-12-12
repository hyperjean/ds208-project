"""Stage 2 - CLEAN. Strings/regex, types, Price x Quantity = Total, item recovery, drops."""
import numpy as np
import pandas as pd

P, Q, T = "Price Per Unit", "Quantity", "Total Spent"

ID_PATTERNS = {
    "Transaction ID": r"^TXN_\d{7}$",
    "Customer ID": r"^CUST_\d{2}$",
    "Item": r"^Item_\d+_[A-Z]+$",
}


def clean_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace on every text column (Discount Applied is handled in fix_types)."""
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col == "Discount Applied":
            continue
        df[col] = df[col].astype("string").str.strip()
    return df


def validate_ids(df: pd.DataFrame) -> dict:
    """Regex-check ID formats; return the number of malformed values per column."""
    report = {}
    for col, pat in ID_PATTERNS.items():
        s = df[col].dropna().astype("string")
        report[col] = int((~s.str.match(pat)).sum())
    return report


def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    """Parse dates, force numbers, standardise Discount Applied to Yes / No / Unknown."""
    df = df.copy()
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")
    for c in (P, Q, T):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    s = df["Discount Applied"].astype("string").str.strip().str.lower()
    df["Discount Applied"] = s.map({"true": "Yes", "false": "No"}).fillna("Unknown")
    return df


def impute_price_qty_total(df: pd.DataFrame) -> pd.DataFrame:
    """If exactly one of Price/Quantity/Total is missing, derive it from the other two.

    Adds `imputed_field` (which one was rebuilt) and `not_derivable` (2+ missing).
    """
    df = df.copy()
    df["imputed_field"] = "none"
    m = df[P].isna() & df[Q].notna() & df[T].notna() & (df[Q] != 0)
    df.loc[m, P] = (df.loc[m, T] / df.loc[m, Q]).round(2)
    df.loc[m, "imputed_field"] = P
    m = df[Q].isna() & df[P].notna() & df[T].notna() & (df[P] != 0)
    df.loc[m, Q] = (df.loc[m, T] / df.loc[m, P]).round(0)
    df.loc[m, "imputed_field"] = Q
    m = df[T].isna() & df[P].notna() & df[Q].notna()
    df.loc[m, T] = (df.loc[m, P] * df.loc[m, Q]).round(2)
    df.loc[m, "imputed_field"] = T
    df["not_derivable"] = df[[P, Q, T]].isna().any(axis=1)
    return df


def recover_items(df: pd.DataFrame) -> pd.DataFrame:
    """Each (Category, Price) maps to exactly one Item: rebuild a lookup and merge it in."""
    known = df.dropna(subset=["Item", P])
    per_pair = known.groupby(["Category", P])["Item"].nunique()
    assert per_pair.max() == 1, "Price -> Item is not unique within a category"
    lookup = (
        known.groupby(["Category", P])["Item"].first().reset_index()
        .rename(columns={"Item": "Item_lookup"})
    )
    df = df.merge(lookup, on=["Category", P], how="left")
    df["item_recovered"] = df["Item"].isna() & df["Item_lookup"].notna()
    df["Item"] = df["Item"].fillna(df["Item_lookup"])
    return df.drop(columns="Item_lookup")


def check_consistency(df: pd.DataFrame) -> int:
    """Number of rows where Price x Quantity differs from Total by more than a cent."""
    c = df.dropna(subset=[P, Q, T])
    return int((np.abs(c[P] * c[Q] - c[T]) > 0.01).sum())


def clean(raw: pd.DataFrame):
    """Run every cleaning rule in order. Returns (clean_df, report)."""
    report = {"rows_raw": len(raw)}
    df = clean_strings(raw)
    report["bad_ids"] = validate_ids(df)
    df = df.drop_duplicates(subset="Transaction ID")
    report["duplicates_removed"] = report["rows_raw"] - len(df)
    df = fix_types(df)
    df = impute_price_qty_total(df)
    df = recover_items(df)

    report["rows_imputed"] = int((df["imputed_field"] != "none").sum())
    report["imputed_by_field"] = df.loc[df["imputed_field"] != "none", "imputed_field"].value_counts().to_dict()
    report["items_recovered"] = int(df["item_recovered"].sum())
    report["imputed_ids"] = df.loc[df["imputed_field"] != "none", "Transaction ID"].tolist()
    report["recovered_ids"] = df.loc[df["item_recovered"], "Transaction ID"].tolist()

    report["rows_dropped"] = int(df["not_derivable"].sum())
    df = df[~df["not_derivable"]].reset_index(drop=True)
    report["rows_clean"] = len(df)
    report["pct_dropped"] = 100 * report["rows_dropped"] / report["rows_raw"]
    report["discount_unknown"] = int((df["Discount Applied"] == "Unknown").sum())
    report["items_still_missing"] = int(df["Item"].isna().sum())
    report["inconsistent_rows"] = check_consistency(df)

    df["Year"] = df["Transaction Date"].dt.year
    df["Month"] = df["Transaction Date"].dt.to_period("M").dt.to_timestamp()
    df["MonthNum"] = df["Transaction Date"].dt.month
    df["Weekday"] = df["Transaction Date"].dt.day_name()
    df = df.drop(columns=["not_derivable", "item_recovered", "imputed_field"])
    return df, report
