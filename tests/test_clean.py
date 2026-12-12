import numpy as np
import pandas as pd
import pytest

from src.clean import (P, Q, T, check_consistency, clean, fix_types,
                       impute_price_qty_total, recover_items, validate_ids)
from src.load import load


def _frame(**over):
    base = {
        "Transaction ID": ["TXN_1000001", "TXN_1000002", "TXN_1000003", "TXN_1000004"],
        "Customer ID": ["CUST_01"] * 4,
        "Category": ["Food"] * 4,
        "Item": ["Item_3_FOOD", None, "Item_3_FOOD", None],
        "Price Per Unit": [8.0, np.nan, 8.0, np.nan],
        "Quantity": [2.0, 5.0, np.nan, np.nan],
        "Total Spent": [16.0, 40.0, 24.0, np.nan],
        "Payment Method": ["Cash"] * 4,
        "Location": ["Online"] * 4,
        "Transaction Date": ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04"],
        "Discount Applied": [True, False, None, True],
    }
    base.update(over)
    return pd.DataFrame(base)


def test_price_is_rebuilt_from_total_and_quantity():
    out = impute_price_qty_total(fix_types(_frame()))
    assert out.loc[1, P] == 8.0
    assert out.loc[1, "imputed_field"] == P


def test_quantity_is_rebuilt_from_total_and_price():
    out = impute_price_qty_total(fix_types(_frame()))
    assert out.loc[2, Q] == 3.0


def test_two_missing_values_are_flagged_not_guessed():
    out = impute_price_qty_total(fix_types(_frame()))
    assert bool(out.loc[3, "not_derivable"])
    assert not out.loc[[0, 1, 2], "not_derivable"].any()


def test_item_is_recovered_through_category_and_price():
    df = impute_price_qty_total(fix_types(_frame()))
    out = recover_items(df)
    assert out.loc[1, "Item"] == "Item_3_FOOD"


def test_discount_becomes_yes_no_unknown():
    out = fix_types(_frame())
    assert out["Discount Applied"].tolist() == ["Yes", "No", "Unknown", "Yes"]


def test_regex_flags_malformed_ids():
    df = _frame()
    df.loc[0, "Transaction ID"] = "TX_12"
    df.loc[1, "Customer ID"] = "CUST_1"
    rep = validate_ids(df)
    assert rep["Transaction ID"] == 1 and rep["Customer ID"] == 1 and rep["Item"] == 0


def test_clean_end_to_end_small_frame():
    out, rep = clean(_frame())
    assert rep["rows_raw"] == 4 and rep["rows_dropped"] == 1 and rep["rows_clean"] == 3
    assert rep["rows_imputed"] == 2
    assert check_consistency(out) == 0
    assert out["Item"].notna().all()


@pytest.fixture(scope="module")
def real():
    return clean(load())


def test_real_data_every_row_satisfies_price_times_quantity(real):
    df, rep = real
    assert rep["inconsistent_rows"] == 0
    assert df[[P, Q, T]].notna().all().all()


def test_real_data_row_accounting_adds_up(real):
    df, rep = real
    assert rep["rows_raw"] - rep["duplicates_removed"] - rep["rows_dropped"] == len(df)
    assert rep["items_still_missing"] == 0
