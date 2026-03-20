import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(subset=["TotalCharges"], inplace=True)
    df.drop(columns=["customerID"], inplace=True)
    return df


def encode_and_split(df: pd.DataFrame, target: str = "Churn"):
    le = LabelEncoder()
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def scale(X_train, X_test):
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), scaler
