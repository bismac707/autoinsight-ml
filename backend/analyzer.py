from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def _safe_float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return None
    return round(float(val), 4)


def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    rows, cols = df.shape
    total_cells = max(rows * cols, 1)
    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    completeness = 1.0 - (missing_cells / total_cells)
    uniqueness = 1.0 - (duplicate_rows / max(rows, 1))
    health_score = round((0.7 * completeness + 0.3 * uniqueness) * 100, 1)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    column_profiles: List[Dict[str, Any]] = []
    total_outliers = 0

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / max(rows, 1)) * 100, 1)
        unique_count = int(series.nunique(dropna=True))

        if col in numeric_cols:
            clean = series.dropna()
            if len(clean) > 0:
                q1 = float(clean.quantile(0.25))
                q3 = float(clean.quantile(0.75))
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outliers = int(((clean < lower) | (clean > upper)).sum()) if iqr > 0 else 0
                total_outliers += outliers

                skew_val = float(stats.skew(clean)) if len(clean) > 2 else 0.0
                hist_counts, hist_edges = np.histogram(clean, bins=min(10, max(4, unique_count)))
                hist_labels = [
                    f"{round(hist_edges[i], 1)}–{round(hist_edges[i+1], 1)}"
                    for i in range(len(hist_counts))
                ]

                column_profiles.append(
                    {
                        "name": col,
                        "type": "numeric",
                        "missing_pct": missing_pct,
                        "unique": unique_count,
                        "mean": _safe_float(clean.mean()),
                        "median": _safe_float(clean.median()),
                        "std": _safe_float(clean.std()),
                        "min": _safe_float(clean.min()),
                        "max": _safe_float(clean.max()),
                        "skewness": _safe_float(skew_val),
                        "outliers": outliers,
                        "chart_labels": hist_labels,
                        "chart_values": [int(x) for x in hist_counts],
                    }
                )
        else:
            vc = series.fillna("Missing").astype(str).value_counts().head(8)
            column_profiles.append(
                {
                    "name": col,
                    "type": "categorical",
                    "missing_pct": missing_pct,
                    "unique": unique_count,
                    "top_value": str(vc.index[0]) if len(vc) > 0 else "N/A",
                    "top_freq": int(vc.iloc[0]) if len(vc) > 0 else 0,
                    "outliers": 0,
                    "chart_labels": [str(x) for x in vc.index.tolist()],
                    "chart_values": [int(x) for x in vc.values.tolist()],
                }
            )

    # Top pairwise correlations among numeric columns
    strong_correlations = []
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr(method="pearson")
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                c1, c2 = numeric_cols[i], numeric_cols[j]
                r_val = corr_matrix.loc[c1, c2]
                if pd.notna(r_val):
                    strong_correlations.append(
                        {
                            "feature_a": c1,
                            "feature_b": c2,
                            "r": round(float(r_val), 3),
                            "abs_r": abs(float(r_val)),
                        }
                    )
        strong_correlations.sort(key=lambda x: x["abs_r"], reverse=True)

    return {
        "summary": {
            "rows": rows,
            "columns": cols,
            "numeric_count": len(numeric_cols),
            "categorical_count": len(categorical_cols),
            "missing_cells": missing_cells,
            "duplicate_rows": duplicate_rows,
            "total_outliers": total_outliers,
            "health_score": health_score,
        },
        "columns": column_profiles,
        "correlations": strong_correlations[:6],
        "preview": df.head(6).fillna("").to_dict(orient="records"),
    }


def train_and_explain(df: pd.DataFrame, target_col: str) -> Dict[str, Any]:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    clean_df = df.dropna(subset=[target_col]).copy()
    if len(clean_df) < 20:
        raise ValueError("Dataset needs at least 20 non-null target rows to train a reliable model.")

    # Drop ID-like columns that have 100% unique strings and offer zero predictive signal
    feature_cols = []
    for c in clean_df.columns:
        if c == target_col:
            continue
        if clean_df[c].dtype == "object" and clean_df[c].nunique() == len(clean_df):
            continue
        feature_cols.append(c)

    if not feature_cols:
        raise ValueError("No usable predictive feature columns found besides the target.")

    X = clean_df[feature_cols]
    y = clean_df[target_col]

    # Auto-detect task type: Classification vs Regression
    is_numeric_target = pd.api.types.is_numeric_dtype(y)
    unique_targets = y.nunique()
    if not is_numeric_target or unique_targets <= 10:
        task_type = "Classification"
        y = y.astype(str)
    else:
        task_type = "Regression"
        y = y.astype(float)

    num_features = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_features = [c for c in feature_cols if c not in num_features]

    numeric_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", categorical_transformer, cat_features),
        ]
    )

    if task_type == "Classification":
        estimator = RandomForestClassifier(n_estimators=120, random_state=42, max_depth=8)
        scoring = "accuracy"
        metric_name = "Cross-Val Accuracy"
    else:
        estimator = RandomForestRegressor(n_estimators=120, random_state=42, max_depth=8)
        scoring = "r2"
        metric_name = "Cross-Val R² Score"

    model = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])

    cv_folds = min(5, max(2, len(clean_df) // 10))
    if task_type == "Classification":
        min_class_count = int(y.value_counts().min())
        cv_folds = min(cv_folds, max(2, min_class_count))

    try:
        scores = cross_val_score(model, X, y, cv=cv_folds, scoring=scoring)
        metric_value = round(float(np.mean(scores)), 4)
    except Exception:
        metric_value = None

    model.fit(X, y)

    # Aggregate feature importances back to original input columns
    raw_importances = model.named_steps["model"].feature_importances_
    transformed_names = model.named_steps["preprocessor"].get_feature_names_out()

    grouped_importance: Dict[str, float] = {col: 0.0 for col in feature_cols}
    for t_name, imp in zip(transformed_names, raw_importances):
        clean_name = t_name.replace("num__", "").replace("cat__", "")
        matched_col = None
        for col in feature_cols:
            if clean_name == col or clean_name.startswith(f"{col}_"):
                matched_col = col
                break
        if matched_col:
            grouped_importance[matched_col] += float(imp)

    sorted_imp = sorted(grouped_importance.items(), key=lambda x: x[1], reverse=True)
    feature_importances = [
        {"feature": k, "importance_pct": round(v * 100, 1)} for k, v in sorted_imp
    ]

    # Build interactive simulator metadata for top 5 features
    simulator_fields = []
    for item in feature_importances[:5]:
        col = item["feature"]
        if col in num_features:
            s = X[col].dropna()
            simulator_fields.append(
                {
                    "name": col,
                    "kind": "numeric",
                    "min": round(float(s.min()), 2),
                    "max": round(float(s.max()), 2),
                    "default": round(float(s.median()), 2),
                    "step": round(max((float(s.max()) - float(s.min())) / 50.0, 0.01), 2),
                }
            )
        else:
            choices = X[col].dropna().astype(str).unique().tolist()[:12]
            default_choice = str(X[col].mode().iloc[0]) if len(X[col].mode()) > 0 else choices[0]
            simulator_fields.append(
                {
                    "name": col,
                    "kind": "categorical",
                    "choices": choices,
                    "default": default_choice,
                }
            )

    # Default row values for all features (used during live What-If simulation)
    default_row: Dict[str, Any] = {}
    for col in feature_cols:
        if col in num_features:
            default_row[col] = float(X[col].median())
        else:
            default_row[col] = str(X[col].mode().iloc[0]) if len(X[col].mode()) > 0 else ""

    # Plain-English narrative insights
    insights: List[str] = []
    if feature_importances:
        top1 = feature_importances[0]
        insights.append(
            f"Primary Driver: '{top1['feature']}' accounts for {top1['importance_pct']}% of the model's predictive power for '{target_col}'."
        )
    if len(feature_importances) >= 2:
        top2 = feature_importances[1]
        insights.append(
            f"Secondary Signal: Combining '{feature_importances[0]['feature']}' and '{top2['feature']}' explains "
            f"{round(feature_importances[0]['importance_pct'] + top2['importance_pct'], 1)}% of total decision weight."
        )
    if metric_value is not None:
        if task_type == "Classification":
            insights.append(
                f"Model Reliability: Achieved {round(metric_value * 100, 1)}% cross-validated accuracy across {cv_folds} folds on {len(clean_df)} records."
            )
        else:
            insights.append(
                f"Variance Explained: Achieved a cross-validated R² score of {metric_value} across {cv_folds} folds on {len(clean_df)} records."
            )

    skewed_cols = [
        c for c in num_features if len(X[c].dropna()) > 3 and abs(float(stats.skew(X[c].dropna()))) > 1.2
    ]
    if skewed_cols:
        insights.append(
            f"Distribution Alert: {', '.join(skewed_cols[:3])} show strong skewness (> 1.2); tree-based modeling handled non-normality automatically."
        )

    return {
        "task_type": task_type,
        "target_col": target_col,
        "metric_name": metric_name,
        "metric_value": round(metric_value * 100, 1)
        if (metric_value is not None and task_type == "Classification")
        else metric_value,
        "metric_unit": "%" if task_type == "Classification" else "",
        "feature_importances": feature_importances[:8],
        "insights": insights,
        "simulator": {
            "fields": simulator_fields,
            "default_row": default_row,
        },
        "_trained_pipeline": model,
        "_feature_cols": feature_cols,
    }