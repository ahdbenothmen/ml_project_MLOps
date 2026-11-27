from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "classifier.joblib"


def train_model(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model


def save_model(model, path=MODEL_PATH):
    path.parent.mkdir(exist_ok=True)
    joblib.dump(model, path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path=MODEL_PATH):
    return joblib.load(path)
