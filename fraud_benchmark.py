"""Leak-free fraud benchmark: time-ordered split, train-only fitting, PR-AUC, cost-based thresholds.
python fraud_benchmark.py --csv creditcard.csv [--no-dnn] [--out results]
Expects the Kaggle 'creditcard.csv' columns: Time, V1..V28, Amount, Class.
"""
import argparse, json, os, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, confusion_matrix

COST_FN, COST_FP = 100.0, 1.0      # ASSUMPTION: a missed fraud costs 100x a false alarm. State this in your README.

def load(path):
    df = pd.read_csv(path).sort_values("Time").reset_index(drop=True)
    df["Amount"] = np.log1p(df["Amount"])
    X = df.drop(columns=["Class", "Time"]).values.astype("float32"); y = df["Class"].values.astype(int)
    n = len(df); a, b = int(.6 * n), int(.8 * n)                 # chronological: 60% train / 20% val / 20% test
    return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])

def pick_thresholds(y, s):
    """Thresholds chosen on VALIDATION data only."""
    p, r, t = precision_recall_curve(y, s); p, r = p[:-1], r[:-1]
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    ok = np.where(p >= 0.90)[0]
    out = {"max_f1": t[np.argmax(f1)], "prec90": t[ok[np.argmax(r[ok])]] if len(ok) else t[np.argmax(f1)]}
    cand = np.unique(np.quantile(s, np.linspace(0.90, 0.9999, 400)))
    cost = [COST_FN * ((s < c) & (y == 1)).sum() + COST_FP * ((s >= c) & (y == 0)).sum() for c in cand]
    out["min_cost"] = cand[int(np.argmin(cost))]
    return out

def at(y, s, thr):
    pred = s >= thr; tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), tp=int(tp), fp=int(fp), fn=int(fn),
                cost_per_1000=(COST_FN * fn + COST_FP * fp) / len(y) * 1000)

def boot_ci(y, s, fn, n=300, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum(): v.append(fn(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])

def dnn(Xtr, ytr, Xva, yva, seed=0):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    m = tf.keras.Sequential([tf.keras.layers.Input((Xtr.shape[1],))] + sum(
        ([tf.keras.layers.Dense(u, activation="relu", kernel_initializer="he_normal"),
          tf.keras.layers.BatchNormalization()] for u in (64, 32)), []) +
        [tf.keras.layers.Dropout(0.3), tf.keras.layers.Dense(1, activation="sigmoid")])
    m.compile("adam", "binary_crossentropy", metrics=[tf.keras.metrics.AUC(curve="PR", name="prauc")])
    n, pos = len(ytr), ytr.sum()
    cw = {0: n / (2 * (n - pos)), 1: n / (2 * max(pos, 1))}                # correct orientation: rare class gets the BIG weight
    m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=60, batch_size=2048, class_weight=cw, verbose=0,
          callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_prauc", mode="max", patience=8, restore_best_weights=True)])
    return lambda X: m.predict(X, verbose=0).ravel()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--no-dnn", action="store_true")
    ap.add_argument("--out", default="results"); a = ap.parse_args()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load(a.csv)
    sc = StandardScaler().fit(Xtr); Str, Sva, Ste = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)   # fit on TRAIN only
    neg, pos = (ytr == 0).sum(), (ytr == 1).sum()
    models = {
        "Logistic regression": (lambda: LogisticRegression(class_weight="balanced", max_iter=2000).fit(Str, ytr), lambda m, S, X: m.predict_proba(S)[:, 1]),
        "Random forest": (lambda: RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=0).fit(Xtr, ytr), lambda m, S, X: m.predict_proba(X)[:, 1]),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = (lambda: XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=neg / pos, eval_metric="aucpr", random_state=0, n_jobs=-1).fit(Xtr, ytr),
                             lambda m, S, X: m.predict_proba(X)[:, 1])
    except ImportError: print("xgboost missing: skipped")
    if not a.no_dnn:
        models["DNN (TensorFlow)"] = (lambda: dnn(Str, ytr, Sva, yva), lambda m, S, X: m(S))
    rows = []
    for name, (fit, score) in models.items():
        print("training", name, flush=True); m = fit()
        sva, ste = score(m, Sva, Xva), score(m, Ste, Xte); th = pick_thresholds(yva, sva)
        lo, hi = boot_ci(yte, ste, average_precision_score)
        r = dict(model=name, roc_auc=roc_auc_score(yte, ste), pr_auc=average_precision_score(yte, ste), pr_lo=lo, pr_hi=hi,
                 **{f"{k}": at(yte, ste, v) for k, v in th.items()})
        rows.append(r)
    os.makedirs(a.out, exist_ok=True)
    md = [f"train {len(ytr)} ({ytr.sum()} fraud) | val {len(yva)} ({yva.sum()}) | test {len(yte)} ({yte.sum()} fraud); chronological split, scaler fit on train only",
          f"cost assumption: missed fraud = {COST_FN:g} x false alarm\n",
          "| Model | ROC-AUC | PR-AUC [95% CI] | Recall @ val-chosen 90%-precision thr. | Precision there | Cost per 1000 tx (min-cost thr.) |", "|---|---|---|---|---|---|"]
    for r in rows:
        p = r["prec90"]; c = r["min_cost"]
        md.append(f"| {r['model']} | {r['roc_auc']:.4f} | {r['pr_auc']:.3f} [{r['pr_lo']:.3f}, {r['pr_hi']:.3f}] | {p['recall']:.3f} | {p['precision']:.3f} | {c['cost_per_1000']:.2f} |")
    open(f"{a.out}/fraud_results.md", "w").write("\n".join(md)); json.dump(rows, open(f"{a.out}/fraud_results.json", "w"), indent=1, default=float)
    print("\n".join(md))

if __name__ == "__main__":
    main()
