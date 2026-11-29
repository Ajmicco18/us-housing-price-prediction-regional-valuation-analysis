from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from configs.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_model_pipeline(model) -> Pipeline:
    """Build a model pipeline that imputes/scales numeric and encodes categorical features."""

    # Building the numeric pipeline
    numeric_pipeline = Pipeline(
        [
            ("distance_scaler", StandardScaler()),
            ("imputer", KNNImputer(n_neighbors=10)),
            ("scaler", StandardScaler()),
        ]
    )

    # building the categorical data pipeline
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # creating the column preprocessing object using the categorical and numerical pipelines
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
