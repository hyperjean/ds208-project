# 🛒 Clockwork Checkout

**Does anything (category, season, channel, payment or discount) actually change how much our customers spend?**

Short answer: **barely.** Only product category shows a statistically detectable effect on spend per transaction, and it explains about 0.3% of the variation. Discounts, channel (online / in-store), payment method and month of year do nothing measurable to basket size. The one real lever is *traffic*: January brings about 10% more transactions per day, which is worth roughly +13% revenue, not the +40% a naive monthly total suggests (the **catch question** in Section 6 of the notebook).

Data: 12,575 retail transactions, 1 Jan 2022 to 18 Jan 2025 (`data/retail_store_sales.csv`).

## Repository layout

```
clockwork-checkout/
├── README.md
├── requirements.txt          pinned versions (Python 3.13)
├── pytest.ini
├── data/
│   └── retail_store_sales.csv        raw file, never modified
├── src/
│   ├── load.py               Stage 1  read the raw CSV
│   ├── clean.py              Stage 2  regex, types, imputation, merge, drops (+ report)
│   ├── analyse.py            Stage 3  summaries, CIs, ANOVA / Kruskal, effect sizes, season test
│   └── plots.py              Stage 4  matplotlib / seaborn figures
├── notebooks/
│   └── clockwork_checkout.ipynb      the story: runs top to bottom, outputs included
├── tests/
│   ├── test_clean.py
│   ├── test_analyse.py
│   └── test_notebook.py              executes the notebook end to end
└── talk/
    └── talk_notes.md         one-message talk, with speaker notes
```

The notebook only *tells* the story; every function lives in `src/` and is tested.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name python3       # only if Jupyter cannot find a kernel
jupyter nbconvert --to notebook --execute --inplace notebooks/clockwork_checkout.ipynb
pytest                                                    # 22 tests, includes a full notebook run
```

Open `notebooks/clockwork_checkout.ipynb` in Jupyter or VS Code and choose **Run All**. The notebook finds the repo root by itself, so it works whether Jupyter was started in the repo root or in `notebooks/`.

## What the pipeline does

| Stage | Where | What |
|---|---|---|
| Load | `src/load.py` | `read_csv`, untouched copy kept as `raw` |
| Clean | `src/clean.py` | trim strings, regex-validate IDs, parse types, standardise discount to Yes / No / Unknown, rebuild any one missing of Price / Quantity / Total, recover missing Items through a `merge`, drop rows with two missing money fields. Returns `(clean_df, report)` |
| Analyse | `src/analyse.py` | group means with 95% CIs, ANOVA + Kruskal-Wallis per lever, η² effect size, Bonferroni-corrected scorecard, Tukey pairs, calendar-coverage-aware season test |
| Visualise | `src/plots.py` | one accent colour for the point, grey for context, bars start at zero |
| Communicate | notebook §5 | verdict table and recommendations |
| The catch | notebook §6 | the question that looks easy, answered last |

## Cleaning outcome

| | Rows |
|---|---|
| Raw | 12,575 |
| Rescued (Price rebuilt from Total ÷ Quantity) | 609 |
| Item names recovered | 1,213 |
| Dropped (Quantity and Total both missing) | 604 (4.8%) |
| Clean | 11,971 |
| Rows where Price × Quantity ≠ Total | 0 |

Dropped rows are not a biased slice (chi-square p > 0.1 on category, location, payment method and year). The 33% of missing discount flags are kept as **Unknown** and excluded from discount tests, never guessed.

## How to check this yourself

1. **Tests pass:** `pytest` shows 22 passed.
2. **Notebook runs top to bottom:** *Kernel → Restart & Run All* finishes with no errors and no cell run out of order.
3. **Numbers match:** the cleaning table above equals the printout in notebook §2; the category means equal the original notebook's table (Butchers 139.1 … Milk Products 119.0).
4. **Pins are real:** in a fresh environment `pip install -r requirements.txt` installs without conflicts.

## Known limits

- Measures spend *per transaction*; no margin, cost, or repeat-customer data.
- The file records pre-discount amounts (Price × Quantity = Total even on discounted rows), so the cost of discounts cannot be measured.
- The price ladder is identical across all eight categories, which is unusual for real retail; confirm the dataset's provenance before generalising.
- Only three full years: a January trend of +25%, +17%, +9% over its own year is suggestive, not proven.
