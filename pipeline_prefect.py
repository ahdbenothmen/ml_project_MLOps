import argparse
import sys
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn

from prefect import flow, task

from src.data_loader import load_data, explore_data
from src.visualization import plot_all
from src.preprocessing import preprocess_data, split_data
from src.train import train_model, save_model, load_model
from src.evaluation import evaluate_model, predict_example

# Chemin du projet
BASE_DIR = Path(__file__).resolve().parent


# -----------------------------
# TASK 1 : Installer les dépendances
# -----------------------------
REPO_URL = "https://github.com/ahdbenothmen/ml_project_MLOps.git"


@task(name="Récupérer le projet (git)")
def fetch_project():
    if (BASE_DIR / ".git").exists():
        cmd = ["git", "-C", str(BASE_DIR), "pull", "--ff-only"]
    else:
        cmd = ["git", "clone", REPO_URL, str(BASE_DIR)]
    subprocess.run(cmd, check=True)


@task(name="Installer les dépendances")
def install_dependencies():
    requirements = BASE_DIR / "requirements.txt"

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(requirements), "--no-deps"],
        check=True,
    )


# -----------------------------
# Étape 04 : tâches de suivi du code
# (uniquement main.py, pipeline_prefect.py et src/*.py,
#  pour ne pas scanner venv/)
# -----------------------------
CODE_TARGETS = [
    str(BASE_DIR / "main.py"),
    str(BASE_DIR / "pipeline_prefect.py"),
    str(BASE_DIR / "src" / "__init__.py"),
    str(BASE_DIR / "src" / "data_loader.py"),
    str(BASE_DIR / "src" / "preprocessing.py"),
    str(BASE_DIR / "src" / "train.py"),
    str(BASE_DIR / "src" / "evaluation.py"),
    str(BASE_DIR / "src" / "visualization.py"),
    str(BASE_DIR / "app.py"),
    str(BASE_DIR / "src" / "prediction.py"),
]
TEST_TARGETS = [
    str(BASE_DIR / "tests" / "test_preprocessing.py"),
    str(BASE_DIR / "tests" / "test_security.py"),
    str(BASE_DIR / "tests" / "test_api.py"),
]


def _run(cmd):
    subprocess.run([sys.executable, "-m", *cmd], check=True, cwd=BASE_DIR)


@task(name="Formater le code (black)")
def format_code():
    _run(["black", *CODE_TARGETS])


@task(name="Qualité du code (flake8)")
def check_quality():
    _run(["flake8", "--max-line-length=88", "--extend-ignore=E203,E402", *CODE_TARGETS])


@task(name="Sécurité du code (bandit)")
def check_security():

    _run(["bandit", "-q", "-ll", *CODE_TARGETS])


@task(name="Tests unitaires (pytest)")
def run_tests():
    _run(["pytest", "-v", *TEST_TARGETS])


@flow(name="code")
def code_flow():
    format_code()
    check_quality()
    check_security()
    run_tests()


# -----------------------------
# TASK 2 : Préparation des données
# -----------------------------
@task(name="Préparer les données")
def prepare_data():
    df = load_data()

    explore_data(df)
    plot_all(df)

    X, y = preprocess_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    return X_train, X_test, y_train, y_test


# -----------------------------
# TASK 3 : Entraînement du modèle
# -----------------------------
@task(name="Entraîner le modèle")
def train(X_train, y_train):
    model = train_model(X_train, y_train)
    return model


# -----------------------------
# TASK 4 : Sauvegarder le modèle
# -----------------------------
@task(name="Sauvegarder le modèle")
def save(model):
    save_model(model)


# -----------------------------
# TASK 5 : Charger le modèle
# -----------------------------
@task(name="Charger le modèle")
def load():
    return load_model()


# -----------------------------
# TASK 6 : Évaluer le modèle
# -----------------------------
@task(name="Évaluer le modèle")
def evaluate(model, X_test, y_test):
    mlflow.set_experiment("ml_project")

    with mlflow.start_run():
        metrics = evaluate_model(model, X_test, y_test)

        mlflow.log_metrics(metrics)

        predict_example(model)

    return metrics


# -----------------------------
# FLOW 1 : Entraînement
# -----------------------------
@flow(name="train")
def train_flow():
    X_train, X_test, y_train, y_test = prepare_data()

    mlflow.set_experiment("ml_project")

    with mlflow.start_run():
        model = train(X_train, y_train)

        mlflow.log_params(model.get_params())

        mlflow.sklearn.log_model(
            model, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        save(model)

    return model


# -----------------------------
# FLOW 2 : Évaluation
# -----------------------------
@flow(name="evaluate")
def evaluate_flow():
    X_train, X_test, y_train, y_test = prepare_data()

    model = load()

    metrics = evaluate(model, X_test, y_test)

    return metrics


# -----------------------------
# FLOW 3 : Pipeline complet
# -----------------------------
@flow(name="all")
def all_flow():
    fetch_project()
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()

    X_train, X_test, y_train, y_test = prepare_data()

    mlflow.set_experiment("ml_project")

    with mlflow.start_run():
        model = train(X_train, y_train)

        mlflow.log_params(model.get_params())

        mlflow.sklearn.log_model(
            model, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        save(model)

    metrics = evaluate(model, X_test, y_test)

    return metrics


# -----------------------------
# Atelier 4 : Lancer l'API FastAPI
# -----------------------------
@task(name="Lancer l'API (uvicorn)")
def launch_api(host="127.0.0.1", port=8001):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            host,
            "--port",
            str(port),
        ],
        check=True,
        cwd=BASE_DIR,
    )


@flow(name="api")
def api_flow():
    launch_api()


# -----------------------------
# Lancement depuis le terminal
# -----------------------------
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow", choices=["all", "train", "evaluate", "code", "api"], default="all"
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow == "train":
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "code":
        code_flow()

    elif args.flow == "api":
        api_flow()
