import numpy as np
from sklearn.metrics import roc_auc_score, f1_score
from xgboost import XGBClassifier

PARAMS = dict(
    n_estimators=2000,        # upper limit; early stopping picks the real number
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    eval_metric="auc",
    early_stopping_rounds=50,
    n_jobs=-1,                # use -2 to leave one core free on a laptop
    random_state=42,
)


def train_xgboost(X_train, y_train, X_val, y_val, classes, params=PARAMS):
    """Train one model per class. XGBoost handles NaN natively, so no imputer is needed."""
    X_train, X_val = np.asarray(X_train, dtype=float), np.asarray(X_val, dtype=float)
    models = {}
    for i, c in enumerate(classes):
        pos = y_train[:, i].sum()
        neg = len(y_train) - pos
        model = XGBClassifier(**params, scale_pos_weight=neg / max(pos, 1))  # handles class imbalance
        model.fit(X_train, y_train[:, i], eval_set=[(X_val, y_val[:, i])], verbose=False)
        models[c] = model
        print(f"{c:5s} trained, best iteration: {model.best_iteration + 1}")
    return models


def predict_proba(models, X, classes):
    """(n_samples, n_classes) array of probabilities."""
    X = np.asarray(X, dtype=float)
    return np.column_stack([
        models[c].predict_proba(X, iteration_range=(0, models[c].best_iteration + 1))[:, 1]
        for c in classes
    ])


def report(models, X, y, classes, name):
    proba = predict_proba(models, X, classes)
    print(f"\n{name} results")
    for i, c in enumerate(classes):
        auc = roc_auc_score(y[:, i], proba[:, i])
        f1 = f1_score(y[:, i], proba[:, i] > 0.5)
        print(f"  {c:5s} AUROC={auc:.3f}  F1={f1:.3f}")
    print(f"  macro AUROC = {roc_auc_score(y, proba, average='macro'):.3f}")


def main():
    from randomforest_train import load_metadata, build_feature_table, SUPERCLASSES

    df = load_metadata()
    feats = build_feature_table(df)              # loads your cached features
    data = df.join(feats, how="inner")
    feature_cols = feats.columns.tolist()

    train = data[data["strat_fold"] <= 8]
    val = data[data["strat_fold"] == 9]
    test = data[data["strat_fold"] == 10]
    y_train, y_val, y_test = (d[SUPERCLASSES].values for d in (train, val, test))

    models = train_xgboost(train[feature_cols], y_train, val[feature_cols], y_val, SUPERCLASSES)

    report(models, val[feature_cols], y_val, SUPERCLASSES, "val")
    report(models, test[feature_cols], y_test, SUPERCLASSES, "test")

    for c, m in models.items():
        m.save_model(f"xgb_{c}.json")
    print("\nSaved models as xgb_<class>.json")


if __name__ == "__main__":
    main()