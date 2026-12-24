# Credit Card Fraud Detection: Leak-Free Benchmark

Compares logistic regression, random forest, XGBoost and a TensorFlow DNN on the public ULB credit card fraud dataset (284,807 transactions, 492 frauds, 0.172%), using an evaluation protocol designed to avoid optimistic estimates.

## Protocol
- **Chronological split** by `Time`: first 60% train, next 20% validation, last 20% test (train 170,884 rows / 360 frauds; validation 56,961 / 57; test 56,962 / 75).
- Scaling and all fitting use the **training split only**. Class imbalance is handled with class weights (`balanced` for logistic regression, `balanced_subsample` for the forest, `scale_pos_weight` for XGBoost, weighted loss for the DNN).
- Decision thresholds are chosen on the **validation** split, never the test split: one targeting 90% precision, and one minimizing an *assumed* cost (a missed fraud costs 100x a false alarm; this ratio is an assumption, not a measured business cost).
- Metrics: PR-AUC with a 95% bootstrap CI over test rows, ROC-AUC from predicted probabilities, recall and precision at the validation-chosen threshold, cost per 1,000 transactions.

## Results (test split, single run, default-ish hyperparameters)
| Model | ROC-AUC | PR-AUC [95% CI] | Recall at val-chosen ~90%-precision threshold | Precision there | Cost / 1000 tx |
|---|---|---|---|---|---|
| Logistic regression | 0.9818 | 0.777 [0.689, 0.872] | 0.653 | 0.961 | 23.49 |
| Random forest | 0.9478 | 0.821 [0.739, 0.900] | 0.760 | 0.877 | 20.28 |
| XGBoost | 0.9779 | 0.795 [0.711, 0.877] | 0.747 | 0.889 | 25.68 |
| DNN (TensorFlow) | 0.9619 | 0.760 [0.640, 0.860] | 0.680 | 0.944 | 27.09 |

**Reading it:** the confidence intervals overlap heavily, so with only 75 test frauds no model is clearly better. The DNN did not beat the simpler models. ROC-AUC and PR-AUC disagree (the forest has the lowest ROC-AUC but the highest PR-AUC), which is why PR-AUC is the primary metric for a 0.17% positive rate. Precision at the test threshold drifts from the 90% target because the threshold was set on only 57 validation frauds.

## Limitations
- One run, one seed per model; the CI reflects test-set sampling only, not training variance. Hyperparameters were not tuned extensively.
- The dataset covers two days, so the "chronological" test set is the last ~10 hours.
- Cost numbers depend entirely on the assumed 100:1 ratio and have no confidence interval.

## Reproduce
```bash
pip install pandas pyarrow scikit-learn xgboost tensorflow
python get_creditcard.py                       # downloads the public data (OpenML id 1597) to creditcard.csv
python fraud_benchmark.py --csv creditcard.csv # writes results/fraud_results.md
```

## Note on the original notebook
`legacy/Credit_Card_Fraud_Detection.ipynb` is the first version of this project. It used a random 70/30 split and reported a DNN ROC-AUC of 0.9596 (its ROC plot is mislabeled "CatBoost"), had class weighting commented out in the main neural-network runs, and did not report PR-AUC. This benchmark replaces it.
