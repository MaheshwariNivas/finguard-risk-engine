import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import psycopg2
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DB_CONFIG = {
    "dbname": os.getenv("PGDATABASE", "finguard_db"),
    "user": os.getenv("PGUSER", "rama"),
}

# Exact 34 features used in both training and real-time API
FEATURE_COLS = (
    ["amount"]
    + [f"v{i}" for i in range(1, 29)]
    + ["tx_count_1h", "amount_mean_1h", "amount_diff_1h", "sec_since_last_tx", "is_rapid_burst"]
)


def load_data():
    query = """
        SELECT t.time_elapsed_sec, t.amount::FLOAT AS amount, t.is_fraud, tf.*, ef.*
        FROM transactions t
        JOIN transaction_features tf ON t.transaction_id = tf.transaction_id
        JOIN engineered_features ef ON t.transaction_id = ef.transaction_id
        ORDER BY t.time_elapsed_sec ASC, t.transaction_id ASC;
    """
    conn = psycopg2.connect(**DB_CONFIG)
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df.loc[:, ~df.columns.duplicated()]


def evaluate(name, y_true, scores, amounts, threshold):
    pr_auc = average_precision_score(y_true, scores)
    fpr, tpr, _ = roc_curve(y_true, scores)
    recall_1pct_fpr = tpr[fpr <= 0.01][-1]

    preds = (scores >= threshold).astype(int)
    missed_fraud_loss = amounts[(y_true == 1) & (preds == 0)].sum()
    false_alarm_cost = ((y_true == 0) & (preds == 1)).sum() * 15.0  # $15 per false block
    total_loss = missed_fraud_loss + false_alarm_cost

    print(f"\n[{name}] (threshold={threshold:.2f})")
    print(f"  PR-AUC:          {pr_auc:.4f}")
    print(f"  Recall @ 1% FPR: {recall_1pct_fpr:.2%}")
    print(f"  Total Loss:      ${total_loss:,.2f}")
    return total_loss


def main():
    df = load_data()

    # 1. Time-based split: 70% train, 15% val, 15% test (no shuffling!)
    train_end = int(len(df) * 0.70)
    val_end = int(len(df) * 0.85)
    train, val, test = df[:train_end], df[train_end:val_end], df[val_end:]

    X_train, y_train = train[FEATURE_COLS], train["is_fraud"].values
    X_val, y_val = val[FEATURE_COLS], val["is_fraud"].values
    X_test, y_test = test[FEATURE_COLS], test["is_fraud"].values

    # 2. Train Baseline (Logistic Regression) vs Challenger (LightGBM)
    lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    lr.fit(X_train, y_train)

    lgbm = LGBMClassifier(n_estimators=200, learning_rate=0.05, class_weight="balanced", random_state=42, verbose=-1)
    lgbm.fit(X_train, y_train)

    # 3. Pick best threshold on Validation set (lowest dollar loss)
    thresholds = np.linspace(0.05, 0.95, 19)
    val_scores = lgbm.predict_proba(X_val)[:, 1]
    best_thresh = min(
        thresholds,
        key=lambda t: val["amount"].values[(y_val == 1) & (val_scores < t)].sum()
        + ((y_val == 0) & (val_scores >= t)).sum() * 15.0,
    )

    # 4. Final score on untouched Test set
    evaluate("Logistic Regression", y_test, lr.predict_proba(X_test)[:, 1], test["amount"].values, 0.50)
    evaluate("LightGBM", y_test, lgbm.predict_proba(X_test)[:, 1], test["amount"].values, best_thresh)

    # 5. Save winning model for Phase 3 API
    Path("models").mkdir(exist_ok=True)
    joblib.dump({"model": lgbm, "threshold": float(best_thresh), "features": FEATURE_COLS}, "models/fraud_model.joblib")
    print("\nSaved models/fraud_model.joblib successfully!")


if __name__ == "__main__":
    main()

