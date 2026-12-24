train 170884 (360 fraud) | val 56961 (57) | test 56962 (75 fraud); chronological split, scaler fit on train only
cost assumption: missed fraud = 100 x false alarm

| Model | ROC-AUC | PR-AUC [95% CI] | Recall @ val-chosen 90%-precision thr. | Precision there | Cost per 1000 tx (min-cost thr.) |
|---|---|---|---|---|---|
| Logistic regression | 0.9818 | 0.777 [0.689, 0.872] | 0.653 | 0.961 | 23.49 |
| Random forest | 0.9478 | 0.821 [0.739, 0.900] | 0.760 | 0.877 | 20.28 |
| XGBoost | 0.9779 | 0.795 [0.711, 0.877] | 0.747 | 0.889 | 25.68 |
| DNN (TensorFlow) | 0.9619 | 0.760 [0.640, 0.860] | 0.680 | 0.944 | 27.09 |