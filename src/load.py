"""Stage 1 - LOAD. Read the raw CSV exactly as delivered; change nothing."""
from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "retail_store_sales.csv"


def load(path=DEFAULT_PATH) -> pd.DataFrame:
    """Return the untouched raw transactions."""
    return pd.read_csv(path)
