import pandas as pd
from sklearn.model_selection import train_test_split

from configs.config import DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMN


def load_data():
    df = pd.read_csv(DATA_PATH)

    return df


def clean_data(df):
    clean_df = df.drop_duplicates().copy()

    clean_df[TARGET_COLUMN] = pd.to_numeric(
        clean_df[TARGET_COLUMN], errors="coerce"
    )
    clean_df = clean_df.loc[clean_df[TARGET_COLUMN] > 0].reset_index(drop=True)

    return clean_df


def split_data(df, test_size=0.3, random_state=42):
    """Clean and split the data; preprocessing is fitted later on training data."""
    clean_df = clean_data(df)

    X = clean_df[FEATURE_COLUMNS].copy()
    y = clean_df[TARGET_COLUMN].copy()

    X_test, X_train, y_test, y_train = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_test, X_train, y_test, y_train
