"""Train and evaluate a logistic regression model for purchase prediction.

Uses pandas and NumPy only so the data preparation and classifier are visible
and easy to study. Run from this folder with:
    python predict_purchase.py
"""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "ecommerce_purchase_prediction.csv"
TARGET = "Purchase"
ID_COLUMN = "Customer_ID"
TEST_FRACTION = 0.20
RANDOM_SEED = 42


def sigmoid(z):
    z = np.clip(z, -35, 35)  # keeps exp numerically stable
    return 1.0 / (1.0 + np.exp(-z))


def stratified_split(y, test_fraction=TEST_FRACTION, seed=RANDOM_SEED):
    """Split each class separately, preserving the original class balance."""
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        n_test = max(1, round(len(indices) * test_fraction))
        test_parts.extend(indices[:n_test])
        train_parts.extend(indices[n_test:])
    return np.array(sorted(train_parts)), np.array(sorted(test_parts))


def prepare_features(train, test, numeric_columns, categorical_columns):
    """Fit cleaning/encoding/scaling on train only; apply the same rules to test."""
    train = train.copy()
    test = test.copy()

    # Cap extreme numeric values using training-set IQR fences.
    for col in numeric_columns:
        q1, q3 = train[col].quantile([0.25, 0.75])
        spread = q3 - q1
        low, high = q1 - 1.5 * spread, q3 + 1.5 * spread
        train[col] = train[col].clip(low, high)
        test[col] = test[col].clip(low, high)

        median = train[col].median()
        train[col] = train[col].fillna(median)
        test[col] = test[col].fillna(median)

    # Missing categories receive the most common training category. One-hot
    # columns come only from training categories; unseen test values map to 0s.
    categories = {}
    for col in categorical_columns:
        mode = train[col].mode(dropna=True)
        fill = mode.iloc[0] if not mode.empty else "Unknown"
        train[col] = train[col].fillna(fill).astype(str)
        test[col] = test[col].fillna(fill).astype(str)
        categories[col] = sorted(train[col].unique())

    train_num = train[numeric_columns].astype(float)
    test_num = test[numeric_columns].astype(float)
    means = train_num.mean()
    stds = train_num.std(ddof=0).replace(0, 1)
    train_num = (train_num - means) / stds
    test_num = (test_num - means) / stds

    def encoded(frame):
        parts = [frame[numeric_columns].astype(float)]
        for col in categorical_columns:
            block = pd.DataFrame(
                {f"{col}={value}": (frame[col] == value).astype(float)
                 for value in categories[col]},
                index=frame.index,
            )
            parts.append(block)
        return pd.concat(parts, axis=1)

    # Keep the numeric scaled frame separate so test uses the training scaler.
    train_for_encode = train.copy()
    test_for_encode = test.copy()
    train_for_encode[numeric_columns] = train_num
    test_for_encode[numeric_columns] = test_num
    x_train = encoded(train_for_encode)
    x_test = encoded(test_for_encode).reindex(columns=x_train.columns, fill_value=0)
    return x_train.to_numpy(), x_test.to_numpy(), list(x_train.columns)


def fit_logistic_regression(x, y, learning_rate=0.12, iterations=2500, l2=0.01):
    """Batch-gradient-descent logistic regression with L2 regularization."""
    x_bias = np.column_stack([np.ones(len(x)), x])
    weights = np.zeros(x_bias.shape[1])
    for _ in range(iterations):
        probabilities = sigmoid(x_bias @ weights)
        gradient = (x_bias.T @ (probabilities - y)) / len(y)
        gradient[1:] += l2 * weights[1:]  # do not penalize the intercept
        weights -= learning_rate * gradient
    return weights


def roc_auc(y, scores):
    """Compute ROC-AUC from ranks, averaging ranks for tied scores."""
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    positives = y == 1
    n_pos, n_neg = positives.sum(), (~positives).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main():
    df = pd.read_csv(DATA_PATH)
    if TARGET not in df:
        raise ValueError(f"Missing target column: {TARGET}")
    if not set(df[TARGET].dropna().unique()).issubset({0, 1}):
        raise ValueError("Purchase must contain only 0 and 1")
    if df[TARGET].isna().any():
        raise ValueError("Rows with missing Purchase labels must be removed first")

    print("DATASET OVERVIEW")
    print(f"Rows: {len(df):,} | Columns: {len(df.columns)}")
    print(f"Exact duplicate rows: {df.duplicated().sum()}")
    print("Missing values by column:")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string() if (missing > 0).any() else "None")
    print("Purchase distribution:")
    print(df[TARGET].value_counts().sort_index().rename(index={0: "No purchase", 1: "Purchase"}).to_string())

    # The customer identifier is deliberately excluded: it is not a behavioral
    # signal and can encourage memorization. Purchase is the label, not a feature.
    feature_df = df.drop(columns=[TARGET, ID_COLUMN], errors="ignore")
    numeric_columns = feature_df.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = feature_df.select_dtypes(exclude=np.number).columns.tolist()
    y = df[TARGET].astype(int).to_numpy()
    train_idx, test_idx = stratified_split(y)
    x_train, x_test, feature_names = prepare_features(
        feature_df.iloc[train_idx], feature_df.iloc[test_idx],
        numeric_columns, categorical_columns,
    )
    y_train, y_test = y[train_idx], y[test_idx]

    weights = fit_logistic_regression(x_train, y_train)
    probabilities = sigmoid(np.column_stack([np.ones(len(x_test)), x_test]) @ weights)
    predictions = (probabilities >= 0.4).astype(int)
    tn = int(((y_test == 0) & (predictions == 0)).sum())
    fp = int(((y_test == 0) & (predictions == 1)).sum())
    fn = int(((y_test == 1) & (predictions == 0)).sum())
    tp = int(((y_test == 1) & (predictions == 1)).sum())
    accuracy = (tp + tn) / len(y_test)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = roc_auc(y_test, probabilities)

    print("\nHOLDOUT EVALUATION (20%, stratified, seed=42)")
    print(f"Features after one-hot encoding: {len(feature_names)}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")
    print("Confusion matrix (rows=actual [0,1], columns=predicted [0,1]):")
    print(np.array([[tn, fp], [fn, tp]]))
    examples = pd.DataFrame({
        "Customer_ID": df.iloc[test_idx][ID_COLUMN].to_numpy()
        if ID_COLUMN in df else test_idx,
        "Actual_Purchase": y_test,
        "Predicted_Purchase": predictions,
        "Purchase_Probability": probabilities,
    })
    print("\nEXAMPLE PREDICTIONS FOR HELD-OUT CUSTOMERS")
    print(examples.head(5).assign(
        Purchase_Probability=lambda frame: frame["Purchase_Probability"].round(3)
    ).to_string(index=False))
    coefficients = pd.Series(weights[1:], index=feature_names).sort_values()
    print("\nLargest positive model weights (associated with higher predicted probability):")
    print(coefficients.tail(8).sort_values(ascending=False).to_string())
    print("\nLargest negative model weights (associated with lower predicted probability):")
    print(coefficients.head(8).to_string())
    print("\nNote: weights describe associations in this dataset, not causal effects.")


if __name__ == "__main__":
    main()
