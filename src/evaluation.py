from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    # Binaire ou multi-classes
    n_classes = len(np.unique(y_test))
    avg = "binary" if n_classes == 2 else "weighted"

    # Métriques
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average=avg, zero_division=0),
        "recall": recall_score(y_test, y_pred, average=avg, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, average=avg, zero_division=0),
    }

    # ROC-AUC (si le modèle donne des probabilités)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)
        if n_classes == 2:
            metrics["roc_auc"] = roc_auc_score(y_test, y_proba[:, 1])
        else:
            metrics["roc_auc"] = roc_auc_score(
                y_test, y_proba, multi_class="ovr", average="weighted"
            )

    for name, value in metrics.items():
        print(f"{name} : {value:.4f}")

    # Matrice de confusion
    matrix = confusion_matrix(y_test, y_pred)
    REPORTS_DIR.mkdir(exist_ok=True)
    cm_path = REPORTS_DIR / "confusion_matrix.png"
    ConfusionMatrixDisplay(confusion_matrix=matrix).plot()
    plt.savefig(cm_path)
    plt.close()

    # Enregistrement dans MLflow
    mlflow.log_metrics(metrics)
    mlflow.log_artifact(str(cm_path))

    return metrics


def predict_example(model):
    """Exemple de prédiction (cellule 36 du notebook)."""
    sample = [[850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]]
    print("Prédiction pour l'exemple :", model.predict(sample))
