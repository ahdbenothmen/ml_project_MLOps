import mlflow
import mlflow.sklearn

from src.data_loader import load_data, explore_data
from src.visualization import plot_all
from src.preprocessing import preprocess_data, split_data
from src.train import train_model, save_model
from src.evaluation import evaluate_model, predict_example


def main():
    mlflow.set_experiment("ml_project")

    # Données
    df = load_data()
    explore_data(df)
    plot_all(df)

    X, y = preprocess_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Un run MLflow = une exécution enregistrée
    with mlflow.start_run():
        model = train_model(X_train, y_train)
        mlflow.log_params(model.get_params())  # hyperparamètres

        evaluate_model(model, X_test, y_test)  # métriques + matrice

        # Sauvegarde du modèle (type d'arbre autorisé car modèle de confiance)
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        predict_example(model)
        save_model(model)


if __name__ == "__main__":
    main()
