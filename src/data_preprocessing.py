import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from configs import DATA_PATH


def load_data():
    df = pd.read_csv(DATA_PATH)

    return df


def clean_data(df):

    clean_df = df.drop_duplicates()

    return clean_df


def split_and_preprocess_data(df):

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=30, random_state=42)

    return X_train, X_test, y_train, y_test
