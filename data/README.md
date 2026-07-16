# About the data

`sample_data.csv` is a **synthetic** dataset (500 rows) generated to match the schema and
approximate statistical properties (per-feature mean/std, missingness rate, class imbalance)
of the real dataset used in this project. It exists purely so `src/pipeline.py` is runnable
end-to-end from a fresh clone — it is not the real data and its results are not meaningful
(500 rows with a weak synthetic signal will not reproduce the headline numbers).

## Why the real data isn't here

The real dataset (100,000 customers, 200 anonymised numerical features, provided directly
for this university assignment) was excluded from this public repo. It wasn't sourced from a
public dataset, and data provided under a coursework agreement isn't necessarily cleared for
public redistribution even in anonymised form — so it's kept out to be safe.

## Real dataset schema (for reference)

| Column | Description |
|---|---|
| `ID_code` | Customer identifier (dropped before modelling — not predictive) |
| `target` | 1 = customer applied for business credit, 0 = did not |
| `var_0` … `var_199` | 200 anonymised numerical features |

All headline results in the main README were produced by running `src/pipeline.py` against
the real dataset (full 100,000 rows for Logistic Regression; a real, stratified 20,000-row
20% subsample for the full three-model comparison — see the Methodology note in the main
README for why).
