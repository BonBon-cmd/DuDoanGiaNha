import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def load_settings(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_raw_jsonl(raw_path: str) -> pd.DataFrame:
    rows = []
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not rows:
        raise ValueError("No valid records in raw dataset")

    return pd.DataFrame(rows)


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # Keep only listings that look like valid house-sale ads.
    keep_cols = [
        "ad_id",
        "price",
        "size",
        "rooms",
        "toilets",
        "floors",
        "region_name",
        "area_name",
        "house_type",
        "latitude",
        "longitude",
        "list_time",
        "category_name",
    ]

    for col in keep_cols:
        if col not in df.columns:
            df[col] = np.nan

    out = df[keep_cols].copy()
    out = out.drop_duplicates(subset=["ad_id"], keep="first")
    out = out[out["price"].notna() & (out["price"] > 0)]
    out = out[out["size"].notna() & (out["size"] > 0)]

    for col in ["rooms", "toilets", "floors", "house_type", "latitude", "longitude"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["price_per_m2"] = out["price"] / out["size"]

    # Remove extreme outliers on unit price to improve model stability.
    p01 = out["price_per_m2"].quantile(0.01)
    p99 = out["price_per_m2"].quantile(0.99)
    out = out[(out["price_per_m2"] >= p01) & (out["price_per_m2"] <= p99)]

    # Keep realistic area range while still allowing high-end listings.
    out = out[(out["size"] >= 10) & (out["size"] <= 1000)]
    return out


def train(df: pd.DataFrame):
    feature_cols = [
        "size",
        "rooms",
        "toilets",
        "floors",
        "house_type",
        "latitude",
        "longitude",
        "region_name",
        "area_name",
        "category_name",
    ]

    X = df[feature_cols].copy()
    y = np.log1p(df["price"])

    num_cols = ["size", "rooms", "toilets", "floors", "house_type", "latitude", "longitude"]
    cat_cols = ["region_name", "area_name", "category_name"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            IterativeImputer(
                                max_iter=10,
                                random_state=42,
                                initial_strategy="median",
                            ),
                        )
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    candidates = {
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=1,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=1,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    best_name = None
    best_cv_mae = float("inf")
    best_pipeline = None

    for name, model in candidates.items():
        candidate_pipeline = Pipeline(steps=[("prep", preprocessor), ("model", model)])
        cv_mae = -cross_val_score(
            candidate_pipeline,
            X,
            y,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        ).mean()
        if cv_mae < best_cv_mae:
            best_cv_mae = cv_mae
            best_name = name
            best_pipeline = candidate_pipeline

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    best_pipeline.fit(X_train, y_train)

    pred_log = best_pipeline.predict(X_test)
    y_true = np.expm1(y_test)
    y_pred = np.expm1(pred_log)

    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1.0, None))) * 100.0

    return best_pipeline, best_name, best_cv_mae, mae, mape


def main() -> None:
    parser = argparse.ArgumentParser(description="Train house price prediction model")
    parser.add_argument("--config", default="config/settings.json", help="Path to config JSON")
    args = parser.parse_args()

    cfg = load_settings(args.config)

    raw_path = cfg["raw_output"]
    processed_path = cfg["processed_output"]
    model_path = cfg["model_output"]

    raw_df = read_raw_jsonl(raw_path)
    train_df = prepare_dataframe(raw_df)

    Path(processed_path).parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(processed_path, index=False)

    if len(train_df) < 100:
        raise ValueError("Need at least 100 cleaned records to train a stable model")

    model, best_model_name, cv_mae_log, mae, mape = train(train_df)

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    print(f"Saved processed data: {processed_path}")
    print(f"Saved model: {model_path}")
    print(f"Selected model: {best_model_name}")
    print(f"CV MAE (log-price): {cv_mae_log:.4f}")
    print(f"Evaluation MAE: {mae:,.0f} VND")
    print(f"Evaluation MAPE: {mape:.2f}%")


if __name__ == "__main__":
    main()
