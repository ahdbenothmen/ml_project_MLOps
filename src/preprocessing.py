from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def preprocess_data(df):
    """Encode Gender, supprime les colonnes inutiles, sépare X et y."""
    df = df.copy()
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
    df = df.drop(columns=["Surname", "Geography"])

    X = df.drop(columns=["Exited"])
    y = df["Exited"]
    X = X.drop(columns=["RowNumber", "CustomerId"])
    return X, y


def split_data(X, y, test_size=0.2, random_state=1):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
