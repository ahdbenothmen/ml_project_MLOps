from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Churn_Modelling.csv"


def load_data(path=DATA_PATH):
    """Charge le dataset CSV."""
    return pd.read_csv(path)


def explore_data(df):
    """Affiche un résumé du dataset."""
    print("Colonnes :", list(df.columns))
    print("Dimensions :", df.shape)
    df.info()
    print("\nValeurs manquantes (%) :")
    print(df.isna().sum().sort_values(ascending=False) / len(df))
    print("\nDoublons :", df.duplicated().any())
