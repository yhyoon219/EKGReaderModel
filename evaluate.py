import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, confusion_matrix,
)


def predict_proba_multilabel(model, X):
    return np.column_stack([p[:, 1] for p in model.predict_proba(X)])


def best_thresholds(y_val, proba_val):
    thresholds = []
    for i in range(y_val.shape[1]):
        p, r, t = precision_recall_curve(y_val[:, i], proba_val[:, i])
        f1 = 2 * p * r / (p + r + 1e-12)
        thresholds.append(t[np.argmax(f1[:-1])])  # p and r have one extra entry vs t
    return np.array(thresholds)


def per_class_report(y_true, proba, thresholds, classes):
    rows = []
    for i, c in enumerate(classes):
        pred = proba[:, i] >= thresholds[i]
        tn, fp, fn, tp = confusion_matrix(y_true[:, i], pred, labels=[0, 1]).ravel()
        rows.append({
            "class": c,
            "threshold": round(float(thresholds[i]), 3),
            "AUROC": roc_auc_score(y_true[:, i], proba[:, i]),
            "AvgPrecision": average_precision_score(y_true[:, i], proba[:, i]),
            "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
            "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
            "precision": tp / (tp + fp) if (tp + fp) else np.nan,
            "F1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "prevalence": y_true[:, i].mean(),
        })
    return pd.DataFrame(rows).set_index("class")


def bootstrap_auc_ci(y_true, proba, classes, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    out = {}
    for i, c in enumerate(classes):
        scores = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            if y_true[idx, i].min() == y_true[idx, i].max():
                continue  # resample contained only one class
            scores.append(roc_auc_score(y_true[idx, i], proba[idx, i]))
        lo, hi = np.percentile(scores, [2.5, 97.5])
        out[c] = (round(lo, 3), round(hi, 3))
    return out


def plot_curves(y_true, proba, classes, path="eval_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_true[:, i], proba[:, i])
        axes[0].plot(fpr, tpr, label=f"{c} ({roc_auc_score(y_true[:, i], proba[:, i]):.2f})")
        p, r, _ = precision_recall_curve(y_true[:, i], proba[:, i])
        axes[1].plot(r, p, label=f"{c} ({average_precision_score(y_true[:, i], proba[:, i]):.2f})")
    axes[0].plot([0, 1], [0, 1], "k--", label="chance")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves")
    axes[0].legend()
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_feature_importance(model, feature_cols, top_n=20, path="feature_importance.png"):
    rf = model.named_steps["randomforestclassifier"]
    imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values().tail(top_n)
    imp.plot.barh(figsize=(7, 7), title=f"Top {top_n} feature importances")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return imp.sort_values(ascending=False)


def evaluate(model, X_val, y_val, X_test, y_test, feature_cols, classes):
    proba_val = predict_proba_multilabel(model, X_val)
    proba_test = predict_proba_multilabel(model, X_test)

    thr = best_thresholds(y_val, proba_val)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    print("\n=== Test set, per class (thresholds tuned on validation) ===")
    print(per_class_report(y_test, proba_test, thr, classes).round(3))

    print("\n=== Test AUROC with 95% bootstrap confidence intervals ===")
    for c, (lo, hi) in bootstrap_auc_ci(y_test, proba_test, classes).items():
        print(f"  {c:5s} [{lo}, {hi}]")

    print("\n=== Top 15 features ===")
    print(plot_feature_importance(model, feature_cols).head(15).round(4))

    plot_curves(y_test, proba_test, classes)
    print("\nSaved eval_curves.png and feature_importance.png")