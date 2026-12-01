import pandas as pd
from sklearn.model_selection import train_test_split

from configs.config import (
    DATA_PATH,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)

# loading the data from the data folder


def load_data():
    df = pd.read_csv(DATA_PATH)

    return df

# cleaning the data (remove duplicates and prices <=0)


def clean_data(df):
    clean_df = df.drop_duplicates().copy()

    clean_df[TARGET_COLUMN] = pd.to_numeric(
        clean_df[TARGET_COLUMN], errors="coerce"
    )
    for column in NUMERIC_FEATURES:
        clean_df[column] = pd.to_numeric(clean_df[column], errors="coerce")
    clean_df = clean_df.loc[clean_df[TARGET_COLUMN] > 0].reset_index(drop=True)

    return clean_df


# taking a sample of the data to reduce training time
def sample_data(df, n_rows, stratify_col, random_state):
    if len(df) <= n_rows:
        return df.copy()

    counts = df[stratify_col].value_counts()
    valid_groups = counts[counts >= 2].index
    df_valid = df[df[stratify_col].isin(valid_groups)]

    sampled_df, _ = train_test_split(
        df_valid,
        train_size=n_rows,
        stratify=df_valid[stratify_col],
        random_state=random_state,
    )
    return sampled_df.reset_index(drop=True)


# splitting the data into testing and training sets
def split_data(df, test_size=0.3, random_state=42):
    """Clean and split the data; preprocessing is fitted later on training data."""
    clean_df = clean_data(df)

    X = clean_df[FEATURE_COLUMNS].copy()
    y = clean_df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test
