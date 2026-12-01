from configs.config import PLOTS_PATH
from src.data_preprocessing import clean_data, load_data, sample_data, split_data
from src.descriptive.descriptive import run_descriptive_analysis
from src.predictive.predictive import run_model

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor


def main():

    # reading in, cleaning, and taking a sample of the data
    raw_data = load_data()
    clean_df = clean_data(raw_data)
    sampled_df = sample_data(clean_df, n_rows=50000,
                             stratify_col="state", random_state=51)

    # running descriptive analysis
    summary = run_descriptive_analysis(clean_df)

    # splitting data for predictive analysis
    X_train, X_test, y_train, y_test = split_data(sampled_df)

    # running predictive models
    # ridge regression with alpha = 0.1
    ridge_01 = run_model("Ridge (alpha=0.1)", Ridge(
        alpha=0.1), X_train, X_test, y_train, y_test, PLOTS_PATH)

    # ridge regression with alpha = 10.0
    ridge_10 = run_model("Ridge (alpha=10.0)", Ridge(
        alpha=10.0), X_train, X_test, y_train, y_test, PLOTS_PATH)

    # decision tree regressor
    decision_tree = run_model("Decision Tree", DecisionTreeRegressor(
        max_depth=12, min_samples_leaf=2, random_state=51), X_train, X_test, y_train, y_test, PLOTS_PATH)

    # gradient boosting regressor
    grad_boost = run_model("Gradient Boosting", GradientBoostingRegressor(
        random_state=51), X_train, X_test, y_train, y_test, PLOTS_PATH)

    # tuned gradient boosting regressor
    tuned_model = run_model("Gradient Boosting Tuned", GradientBoostingRegressor(
        random_state=51, learning_rate=0.05, max_depth=3, n_estimators=150), X_train, X_test, y_train, y_test, PLOTS_PATH)


if __name__ == "__main__":
    main()
