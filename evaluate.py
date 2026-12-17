"""
Evaluate and compare the random forest and XGBoost models on PTB-XL.

Needs these files in the same folder:
    randomforest_train.py   (provides load_metadata, build_feature_table, SUPERCLASSES)
    xgboost_train.py        (provides train_xgboost, predict_proba)

Run:
    python evaluate_compare.py            # trains both models, then compares them
    python evaluate_compare.py --reuse    # skip training, reuse saved predictions.npz

Both models use the same features (loaded from your cache) and the same split:
folds 1-8 train, fold 9 validation, fold 10 test.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
    roc_auc_score, roc_curve,
)
from sklearn.pipeline import make_pipeline

from randomforest_train import load_metadata, build_feature_table, SUPERCLASSES
from xgboost_train import train_xgboost, predict_proba as xgb_predict_proba

PRED_FILE = Path("predictions.npz")
N_BOOT = 1000


# ------------------------------------------------------------------ training
def train_random_forest(X_train, y_train):
    """Same settings as randomforest_train.py."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=500, n_jobs=-1,
                               class_weight="balanced", random_state=42),
    ).fit(X_train, y_train)


def rf_predict_proba(model, X):
    return np.column_stack([p[:, 1] for p in model.predict_proba(X)])


# ------------------------------------------------------------------ metrics
def best_thresholds(y_val, proba_val):
    """Per class, the threshold that maximizes F1 on the VALIDATION set."""
    thr = []
    for i in range(y_val.shape[1]):
        p, r, t = precision_recall_curve(y_val[:, i], proba_val[:, i])
        f1 = 2 * p * r / (p + r + 1e-12)
        thr.append(t[np.argmax(f1[:-1])])
    return np.array(thr)


def threshold_table(y, proba, thresholds, classes):
    rows = []
    for i, c in enumerate(classes):
        pred = proba[:, i] >= thresholds[i]
        tn, fp, fn, tp = confusion_matrix(y[:, i], pred, labels=[0, 1]).ravel()
        rows.append({
            "class": c,
            "threshold": thresholds[i],
            "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan,
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
            "avg_precision": average_precision_score(y[:, i], proba[:, i]),
        })
    return pd.DataFrame(rows).set_index("class")


def paired_bootstrap(y, pa, pb, n_boot=N_BOOT, seed=0):
    """Resample the test set and score BOTH models on the same resample every time.
    Returns two arrays (n_boot, n_classes + 1) of AUROCs; the last column is the macro mean."""
    rng = np.random.default_rng(seed)
    n, k = y.shape
    a = np.full((n_boot, k + 1), np.nan)
    b = np.full((n_boot, k + 1), np.nan)
    for j in range(n_boot):
        idx = rng.integers(0, n, n)
        for i in range(k):
            yt = y[idx, i]
            if yt.min() == yt.max():
                continue
            a[j, i] = roc_auc_score(yt, pa[idx, i])
            b[j, i] = roc_auc_score(yt, pb[idx, i])
        a[j, k], b[j, k] = np.nanmean(a[j, :k]), np.nanmean(b[j, :k])
    return a, b


def auroc_table(y, pa, pb, name_a, name_b, classes):
    boot_a, boot_b = paired_bootstrap(y, pa, pb)
    diff = boot_b - boot_a
    rows = []
    for i, c in enumerate(list(classes) + ["MACRO"]):
        if c == "MACRO":
            auc_a = np.mean([roc_auc_score(y[:, j], pa[:, j]) for j in range(len(classes))])
            auc_b = np.mean([roc_auc_score(y[:, j], pb[:, j]) for j in range(len(classes))])
        else:
            auc_a, auc_b = roc_auc_score(y[:, i], pa[:, i]), roc_auc_score(y[:, i], pb[:, i])
        (la, ha), (lb, hb), (ld, hd) = (np.nanpercentile(m[:, i], [2.5, 97.5])
                                        for m in (boot_a, boot_b, diff))
        rows.append({
            "class": c,
            name_a: f"{auc_a:.3f} [{la:.3f}, {ha:.3f}]",
            name_b: f"{auc_b:.3f} [{lb:.3f}, {hb:.3f}]",
            f"diff ({name_b}-{name_a})": f"{auc_b - auc_a:+.3f} [{ld:+.3f}, {hd:+.3f}]",
            "verdict": name_b if ld > 0 else name_a if hd < 0 else "no clear difference",
        })
    return pd.DataFrame(rows).set_index("class")


def agreement_table(y, pa, pb, thr_a, thr_b, classes):
    rows = []
    for i, c in enumerate(classes):
        dis = np.mean((pa[:, i] >= thr_a[i]) != (pb[:, i] >= thr_b[i]))
        rows.append({
            "class": c,
            "rank correlation": spearmanr(pa[:, i], pb[:, i])[0],
            "predictions that differ": dis,
            "AUROC of average": roc_auc_score(y[:, i], (pa[:, i] + pb[:, i]) / 2),
        })
    return pd.DataFrame(rows).set_index("class")


# ------------------------------------------------------------------ plots
def plot_comparison(y, pa, pb, name_a, name_b, classes, path="model_comparison.png"):
    k = len(classes)
    fig, axes = plt.subplots(2, k, figsize=(4 * k, 8))
    for i, c in enumerate(classes):
        for proba, name in ((pa, name_a), (pb, name_b)):
            fpr, tpr, _ = roc_curve(y[:, i], proba[:, i])
            axes[0, i].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y[:, i], proba[:, i]):.3f})")
            p, r, _ = precision_recall_curve(y[:, i], proba[:, i])
            axes[1, i].plot(r, p, label=f"{name} ({average_precision_score(y[:, i], proba[:, i]):.3f})")
        axes[0, i].plot([0, 1], [0, 1], "k--", lw=0.8)
        axes[0, i].set(title=f"{c}: ROC", xlabel="False positive rate")
        axes[1, i].set(title=f"{c}: precision-recall", xlabel="Recall")
        axes[0, i].legend(loc="lower right")
        axes[1, i].legend(loc="upper right")
    axes[0, 0].set_ylabel("True positive rate")
    axes[1, 0].set_ylabel("Precision")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ------------------------------------------------------------------ main
def main(reuse=False):
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    classes = SUPERCLASSES

    if reuse and PRED_FILE.exists():
        d = np.load(PRED_FILE, allow_pickle=True)
        y_val, y_test = d["y_val"], d["y_test"]
        p_rf_val, p_rf, p_xgb_val, p_xgb = d["rf_val"], d["rf"], d["xgb_val"], d["xgb"]
        rf = xgb_models = feature_cols = None
        print(f"Loaded saved predictions from {PRED_FILE}")
    else:
        df = load_metadata()
        feats = build_feature_table(df)                  # your cached features
        data = df.join(feats, how="inner")
        feature_cols = feats.columns.tolist()

        train, val, test = (data[data["strat_fold"] <= 8],
                            data[data["strat_fold"] == 9],
                            data[data["strat_fold"] == 10])
        y_train, y_val, y_test = (d[classes].values for d in (train, val, test))
        X_train, X_val, X_test = (d[feature_cols] for d in (train, val, test))
        print(f"train/val/test sizes: {len(train)}/{len(val)}/{len(test)}")

        print("\nTraining random forest ...")
        t0 = time.time()
        rf = train_random_forest(X_train, y_train)
        t_rf = time.time() - t0

        print("\nTraining XGBoost ...")
        t0 = time.time()
        xgb_models = train_xgboost(X_train, y_train, X_val, y_val, classes)
        t_xgb = time.time() - t0
        print(f"\nTraining time:  RF {t_rf:.0f}s   XGBoost {t_xgb:.0f}s")

        p_rf_val, p_rf = rf_predict_proba(rf, X_val), rf_predict_proba(rf, X_test)
        p_xgb_val = xgb_predict_proba(xgb_models, X_val, classes)
        p_xgb = xgb_predict_proba(xgb_models, X_test, classes)
        np.savez(PRED_FILE, y_val=y_val, y_test=y_test, rf_val=p_rf_val, rf=p_rf,
                 xgb_val=p_xgb_val, xgb=p_xgb)

    # thresholds are tuned on validation only, separately for each model
    thr_rf, thr_xgb = best_thresholds(y_val, p_rf_val), best_thresholds(y_val, p_xgb_val)

    print("\n" + "=" * 78)
    print("TEST AUROC with 95% CIs (paired bootstrap of the test set)")
    print("=" * 78)
    print(auroc_table(y_test, p_rf, p_xgb, "RF", "XGB", classes))

    print("\n" + "=" * 78)
    print("TEST metrics at validation-tuned thresholds")
    print("=" * 78)
    print("\nRandom forest")
    print(threshold_table(y_test, p_rf, thr_rf, classes).round(3))
    print("\nXGBoost")
    print(threshold_table(y_test, p_xgb, thr_xgb, classes).round(3))

    print("\n" + "=" * 78)
    print("How similar are the two models?")
    print("=" * 78)
    ag = agreement_table(y_test, p_rf, p_xgb, thr_rf, thr_xgb, classes)
    print(ag.round(3))
    print(f"\nMacro AUROC of the average of both models: {ag['AUROC of average'].mean():.3f}")

    if rf is not None:
        imp_rf = pd.Series(rf.steps[-1][1].feature_importances_, index=feature_cols)
        imp_xgb = pd.Series(np.mean([m.feature_importances_ for m in xgb_models.values()], axis=0),
                            index=feature_cols)
        print("\n" + "=" * 78)
        print("Top 10 features")
        print("=" * 78)
        top = pd.DataFrame({
            "RF feature": imp_rf.sort_values(ascending=False).head(10).index,
            "RF importance": imp_rf.sort_values(ascending=False).head(10).values,
            "XGB feature": imp_xgb.sort_values(ascending=False).head(10).index,
            "XGB importance": imp_xgb.sort_values(ascending=False).head(10).values,
        })
        print(top.round(4).to_string(index=False))
        overlap = set(imp_rf.nlargest(20).index) & set(imp_xgb.nlargest(20).index)
        print(f"\nOverlap in each model's top 20: {len(overlap)} features")

    plot_comparison(y_test, p_rf, p_xgb, "RF", "XGB", classes)
    print("\nSaved model_comparison.png and predictions.npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true",
                    help="skip training and reuse predictions.npz from the last run")
    main(reuse=ap.parse_args().reuse)