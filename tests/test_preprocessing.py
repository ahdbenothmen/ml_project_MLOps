import pandas as pd

from src.preprocessing import preprocess_data, split_data


def make_df():
    return pd.DataFrame(
        {
            "RowNumber": [1, 2, 3, 4, 5],
            "CustomerId": [10, 11, 12, 13, 14],
            "Surname": ["A", "B", "C", "D", "E"],
            "CreditScore": [600, 650, 700, 750, 800],
            "Geography": ["France", "Spain", "France", "Germany", "Spain"],
            "Gender": ["Male", "Female", "Male", "Female", "Male"],
            "Age": [30, 40, 50, 60, 35],
            "Tenure": [1, 2, 3, 4, 5],
            "Balance": [0.0, 100.0, 200.0, 300.0, 400.0],
            "NumOfProducts": [1, 2, 1, 2, 1],
            "HasCrCard": [1, 0, 1, 0, 1],
            "IsActiveMember": [1, 1, 0, 0, 1],
            "EstimatedSalary": [5e4, 6e4, 7e4, 8e4, 9e4],
            "Exited": [0, 1, 0, 1, 0],
        }
    )


def test_preprocess_removes_useless_columns():
    X, y = preprocess_data(make_df())
    for col in ["Surname", "Geography", "RowNumber", "CustomerId", "Exited"]:
        assert col not in X.columns
    assert len(X) == len(y) == 5


def test_gender_is_encoded():
    X, _ = preprocess_data(make_df())
    assert set(X["Gender"].unique()) <= {0, 1}


def test_split_sizes():
    X, y = preprocess_data(make_df())
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.4)
    assert len(X_train) == 3
    assert len(X_test) == 2
