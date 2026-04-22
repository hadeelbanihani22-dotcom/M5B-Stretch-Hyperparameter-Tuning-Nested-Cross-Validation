import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score


# =========================================
# Configuration
# =========================================
NUMERIC_FEATURES = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "senior_citizen",
    "has_partner",
    "has_dependents",
    "contract_months"
]

DATA_PATH = "data/telecom_churn.csv"
RESULTS_DIR = "results_stretch"


# =========================================
# Part 0 - Load data
# =========================================
def load_and_split(filepath=DATA_PATH, random_state=42):
    df = pd.read_csv(filepath)

    X = df[NUMERIC_FEATURES]
    y = df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state
    )

    return X_train, X_test, y_train, y_test, X, y


# =========================================
# Part 1 - GridSearchCV for Random Forest
# =========================================
def run_rf_grid_search(X_train, y_train, random_state=42):
    rf = RandomForestClassifier(
        random_state=random_state,
        class_weight="balanced"
    )

    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, 10, 20, None],
        "min_samples_split": [2, 5, 10]
    }

    inner_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state
    )

    grid = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring="f1",
        cv=inner_cv,
        n_jobs=-1,
        return_train_score=True
    )

    grid.fit(X_train, y_train)
    return grid


def prepare_rf_heatmap(grid):
    results = pd.DataFrame(grid.cv_results_)

    # Fix min_samples_split at best value
    best_split = grid.best_params_["min_samples_split"]
    filtered = results[results["param_min_samples_split"] == best_split].copy()

    filtered["param_max_depth"] = filtered["param_max_depth"].astype(str)

    heatmap_df = filtered.pivot(
        index="param_max_depth",
        columns="param_n_estimators",
        values="mean_test_score"
    )

    desired_order = ["3", "5", "10", "20", "None"]
    heatmap_df = heatmap_df.reindex(desired_order)

    return heatmap_df, results, best_split


def plot_rf_heatmap(heatmap_df, output_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(heatmap_df.values, aspect="auto")

    ax.set_xticks(range(len(heatmap_df.columns)))
    ax.set_xticklabels(heatmap_df.columns)

    ax.set_yticks(range(len(heatmap_df.index)))
    ax.set_yticklabels(heatmap_df.index)

    ax.set_xlabel("n_estimators")
    ax.set_ylabel("max_depth")
    ax.set_title("Random Forest Grid Search F1 Heatmap")

    for i in range(len(heatmap_df.index)):
        for j in range(len(heatmap_df.columns)):
            value = heatmap_df.iloc[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center")

    fig.colorbar(im, ax=ax, label="Mean CV F1")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# =========================================
# Part 2 - Nested Cross-Validation
# =========================================
def run_nested_cv_rf(X, y):
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)

    inner_scores = []
    outer_scores = []

    rf = RandomForestClassifier(
        class_weight="balanced",
        random_state=42
    )

    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, 10, 20, None],
        "min_samples_split": [2, 5, 10]
    }

    for train_idx, test_idx in outer_cv.split(X, y):
        X_train_outer = X.iloc[train_idx]
        X_test_outer = X.iloc[test_idx]
        y_train_outer = y.iloc[train_idx]
        y_test_outer = y.iloc[test_idx]

        grid = GridSearchCV(
            estimator=rf,
            param_grid=param_grid,
            scoring="f1",
            cv=inner_cv,
            n_jobs=-1
        )

        grid.fit(X_train_outer, y_train_outer)

        inner_scores.append(grid.best_score_)

        best_model = grid.best_estimator_
        y_pred_outer = best_model.predict(X_test_outer)
        outer_f1 = f1_score(y_test_outer, y_pred_outer, zero_division=0)
        outer_scores.append(outer_f1)

    return {
        "inner_mean": np.mean(inner_scores),
        "outer_mean": np.mean(outer_scores),
        "gap": np.mean(inner_scores) - np.mean(outer_scores)
    }


def run_nested_cv_dt(X, y):
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)

    inner_scores = []
    outer_scores = []

    dt = DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    )

    param_grid = {
        "max_depth": [3, 5, 10, 20, None],
        "min_samples_split": [2, 5, 10]
    }

    for train_idx, test_idx in outer_cv.split(X, y):
        X_train_outer = X.iloc[train_idx]
        X_test_outer = X.iloc[test_idx]
        y_train_outer = y.iloc[train_idx]
        y_test_outer = y.iloc[test_idx]

        grid = GridSearchCV(
            estimator=dt,
            param_grid=param_grid,
            scoring="f1",
            cv=inner_cv,
            n_jobs=-1
        )

        grid.fit(X_train_outer, y_train_outer)

        inner_scores.append(grid.best_score_)

        best_model = grid.best_estimator_
        y_pred_outer = best_model.predict(X_test_outer)
        outer_f1 = f1_score(y_test_outer, y_pred_outer, zero_division=0)
        outer_scores.append(outer_f1)

    return {
        "inner_mean": np.mean(inner_scores),
        "outer_mean": np.mean(outer_scores),
        "gap": np.mean(inner_scores) - np.mean(outer_scores)
    }


def save_nested_cv_table(rf_results, dt_results, output_path):
    comparison_df = pd.DataFrame({
        "Metric": [
            "Inner best_score_ (mean across outer folds)",
            "Outer nested CV score (mean across outer folds)",
            "Gap (inner - outer)"
        ],
        "Random Forest": [
            rf_results["inner_mean"],
            rf_results["outer_mean"],
            rf_results["gap"]
        ],
        "Decision Tree": [
            dt_results["inner_mean"],
            dt_results["outer_mean"],
            dt_results["gap"]
        ]
    })

    comparison_df.to_csv(output_path, index=False)
    return comparison_df


# =========================================
# Main
# =========================================
if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test, X, y = load_and_split()

    print("=== Data Overview ===")
    print(f"Train size: {len(X_train)}")
    print(f"Test size: {len(X_test)}")
    print(f"Train churn rate: {y_train.mean():.4f}")

    # -------------------------
    # Part 1
    # -------------------------
    print("\n=== Part 1: Random Forest GridSearchCV ===")
    rf_grid = run_rf_grid_search(X_train, y_train)

    print("Best Parameters:")
    print(rf_grid.best_params_)

    print("Best CV F1 Score:")
    print(round(rf_grid.best_score_, 4))

    heatmap_df, rf_cv_results, best_split = prepare_rf_heatmap(rf_grid)
    print(f"\nHeatmap fixed at best min_samples_split = {best_split}")
    print(heatmap_df)

    plot_rf_heatmap(
        heatmap_df,
        os.path.join(RESULTS_DIR, "rf_grid_heatmap.png")
    )

    rf_cv_results.to_csv(
        os.path.join(RESULTS_DIR, "rf_gridsearch_results.csv"),
        index=False
    )

    # -------------------------
    # Part 2
    # -------------------------
    print("\n=== Part 2: Nested Cross-Validation ===")

    rf_nested = run_nested_cv_rf(X, y)
    dt_nested = run_nested_cv_dt(X, y)

    comparison_df = save_nested_cv_table(
        rf_nested,
        dt_nested,
        os.path.join(RESULTS_DIR, "nested_cv_comparison.csv")
    )

    print("\nNested CV Comparison Table:")
    print(comparison_df.to_string(index=False))

    print("\nSaved outputs:")
    print("- results_stretch/rf_grid_heatmap.png")
    print("- results_stretch/rf_gridsearch_results.csv")
    print("- results_stretch/nested_cv_comparison.csv")