# Credit Application Prediction

Predicts which existing bank customers are likely to apply for business credit in the near
future, so relationship managers can reach out proactively instead of waiting for customers to
self-initiate — and potentially shop the competition first.

**Headline result:** the chosen model (SVM, RBF kernel) achieves **ROC-AUC 0.857**, and
ranking customers by predicted score concentrates **52% of all true future applicants in the
top decile** — a **5.2x uplift** over random selection. If relationship managers work down a
score-ranked call list, they'd find roughly five times more genuine opportunities per call than
calling customers at random.

## The problem

Only ~10% of customers ever apply for business credit, so a model that always predicts "no"
would already be ~90% accurate while being completely useless — it would never flag a
single opportunity. That class imbalance is the central challenge of this project: the goal
isn't raw accuracy, it's *ranking* customers so the ones genuinely likely to apply for credit
rise to the top of the list, which is exactly what ROC-AUC measures and accuracy doesn't.

## Approach

Three classifiers were built and compared on a stratified 70/30 train/test split, each handling
class imbalance via `class_weight="balanced"` rather than resampling:

- **Logistic Regression** — interpretable linear baseline
- **Random Forest** — non-linear, robust to noise, scale-invariant
- **SVM (RBF kernel)** — captures non-linear structure in the high-dimensional, anonymised
  feature space

Data preparation: median imputation for missing values (fit on training data only), IQR-based
outlier clipping, and standardisation (for the two distance-based models). All preprocessing
parameters are learned on the training split only and applied to the test split, to avoid leakage.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **SVM (RBF kernel)** | 0.913 | 0.574 | 0.448 | 0.503 | **0.857** |
| Logistic Regression | 0.786 | 0.277 | 0.737 | 0.403 | 0.847 |
| Random Forest | 0.906 | 0.662 | 0.087 | 0.153 | 0.814 |

![Model comparison](results/model_comparison.png)

SVM was chosen for deployment: highest ROC-AUC and the best balance of precision and
recall. Logistic Regression catches more true applicants (higher recall) but at the cost of far
more false positives — for every genuine applicant it flags, it also flags roughly 2.6 customers
who won't apply, which means a lot of wasted relationship-manager outreach. Random Forest
is precise when it does flag someone, but it misses the vast majority of actual applicants
(recall 0.087) — not useful for a tool meant to *find* opportunities.

![ROC curve](results/roc_curve.png)

### Business uplift

The real payoff isn't the AUC number itself, but what it means for prioritising outreach. Ranking
customers by SVM score and checking how many true applicants land in each decile:

![Decile uplift](results/decile_uplift.png)

The top decile (highest-scored 10% of customers) contains **52% of all customers who will
actually apply for credit** — versus the 10% you'd expect from calling customers at random.
That's the concrete case for using the model: relationship managers working down a
score-sorted list will find genuine opportunities roughly five times faster than working an
unsorted one.

## Methodology note

This is an individually-verified rebuild of a group coursework project, not a re-run of the
original notebook as-is. Two things are worth being upfront about:

1. **Two data scales were used.** Logistic Regression was verified against the full 100,000-row
   dataset (matches the original notebook's cached output exactly: AUC 0.8543). The
   full three-model comparison above, including SVM and Random Forest, was run against a
   real, stratified 20,000-row (20%) subsample of the same data. On a single CPU core,
   RBF-kernel SVM on the full 100k rows doesn't finish in a practical amount of time — a known
   scaling limitation of kernel SVMs, not a defect in the approach. The 20k-row numbers here
   are close to (SVM 0.857 vs. the original coursework's 0.86–0.88) but not identical to the
   full-scale figures reported in the original assignment, precisely because they come from a
   real but smaller sample.
2. **The real dataset isn't included in this repo.** See `data/README.md` for why, and for the
   schema if you want to point the pipeline at your own data.

## Repo structure

```
src/pipeline.py     — full pipeline: preprocessing, all three models, evaluation, charts
data/sample_data.csv — small synthetic sample (schema-matched) so the script runs end-to-end
data/README.md      — data provenance and real-dataset schema
results/             — charts and metrics from the real 20k-row verification run
requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
python src/pipeline.py --data data/sample_data.csv --outdir results
```

Point `--data` at a CSV with the same schema (`ID_code`, `target`, `var_0`...`var_199`) to
reproduce real results — the bundled sample is synthetic and only demonstrates that the code
runs.

## Limitations

- 200 anonymised features with no domain meaning available — feature engineering and
  interpretability are both limited by design (this was true of the original dataset, not an
  artefact of this rebuild).
- No hyperparameter tuning beyond sensible defaults — a production version would benefit
  from a proper grid/random search, particularly for the SVM's `C` and kernel parameters.
- Class imbalance was handled via class weighting only; resampling approaches (SMOTE,
  undersampling) weren't compared.
