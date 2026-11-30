import re

import altair as alt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from configs.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_model_pipeline(model) -> Pipeline:
    """Build a pipeline that imputes/scales numeric and encodes categorical features."""
    numeric_pipeline = Pipeline(
        [
            ("distance_scaler", StandardScaler()),
            ("imputer", KNNImputer(n_neighbors=10)),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("model", model),
        ]
    )


def evaluate_model(name: str, fitted_model, X_test, y_test) -> tuple[dict, pd.Series]:
    """Evaluate a fitted model on held-out test data and return metrics + predictions."""
    preds = fitted_model.predict(X_test)

    rmse = root_mean_squared_error(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"[{name}] RMSE: ${rmse:,.2f} | MAE: ${mae:,.2f} | R²: {r2:.4f}")
    metrics = {
        "Model": name,
        "RMSE ($)": round(rmse, 2),
        "MAE ($)": round(mae, 2),
        "R2 Score": round(r2, 4),
    }
    return metrics, preds


def plot_regression_fit(
    name, y_test, preds, output_dir, max_points: int = 3000
):
    """Plot Actual vs. Predicted prices with a best-fit regression line."""
    plot_df = pd.DataFrame({"Actual": y_test, "Predicted": preds})

    # Sample points to avoid Altair's 5,000-row limit and keep scatter plot readable
    if len(plot_df) > max_points:
        plot_df = plot_df.sample(n=max_points, random_state=51)

    base = alt.Chart(plot_df).encode(
        x=alt.X("Actual:Q", title="Actual Price (USD)",
                axis=alt.Axis(format="$,.0f")),
        y=alt.Y("Predicted:Q", title="Predicted Price (USD)",
                axis=alt.Axis(format="$,.0f")),
    )

    points = base.mark_circle(size=25, opacity=0.35, color="#2b5c8f")

    best_fit = base.transform_regression("Actual", "Predicted").mark_line(
        color="#d95f02", size=2.5
    )

    chart = (
        (points + best_fit)
        .properties(
            title=f"{name}: Actual vs. Predicted Price (Best-Fit Line)",
            width=550,
            height=400,
        )
        .configure_view(strokeWidth=0)
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    chart.save(output_dir / f"{name}_fit.png", scale_factor=3)
    return chart


def run_model(
    name,
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    output_dir
):
    """
    Train, optionally tune, evaluate, and plot a single regression model.
    Pass param_grid (with 'model__' prefixes) to run GridSearchCV.
    """
    pipeline = build_model_pipeline(model)

    pipeline.fit(X_train, y_train)
    fitted_model = pipeline

    metrics, preds = evaluate_model(name, fitted_model, X_test, y_test)
    plot_regression_fit(name, y_test, preds, output_dir)

    return metrics
