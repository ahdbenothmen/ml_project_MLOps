import pandas as pd

FEATURE_COLUMNS = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

# Même encodage que LabelEncoder (ordre alphabétique) dans preprocessing.py
GENDER_MAP = {"Female": 0, "Male": 1}


def predict(model, features: dict) -> dict:
    """Prédit si le client va quitter la banque (1) ou rester (0)."""
    data = dict(features)
    data["Gender"] = GENDER_MAP[data["Gender"]]

    df = pd.DataFrame([data])[FEATURE_COLUMNS]
    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])
    return {"prediction": prediction, "churn_probability": round(probability, 4)}
