from pathlib import Path
import matplotlib

matplotlib.use("Agg")  # sauvegarde dans des fichiers, sans fenêtre
import matplotlib.pyplot as plt
import seaborn as sns

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def _bar(df, column, width, filename):
    plt.figure(figsize=(30, 15))
    sns.barplot(x=column, y="Exited", data=df[:100], width=width)
    plt.savefig(REPORTS_DIR / filename)
    plt.close()


def plot_all(df):
    """Génère tous les graphiques dans le dossier reports/."""
    REPORTS_DIR.mkdir(exist_ok=True)

    _bar(df, "Age", 0.5, "exited_by_age.png")
    _bar(df, "Gender", 0.1, "exited_by_gender.png")
    _bar(df, "Geography", 0.1, "exited_by_geography.png")
    _bar(df, "Tenure", 0.2, "exited_by_tenure.png")

    sns.set(style="darkgrid")
    grid = sns.pairplot(
        df[0:500],
        x_vars=["CreditScore"],
        y_vars=["Balance"],
        height=8,
        aspect=1,
        kind="scatter",
    )
    grid.savefig(REPORTS_DIR / "creditscore_vs_balance.png")
    plt.close("all")

    plt.figure()
    plt.pie(
        df["Exited"].value_counts(), labels=["Not Exited", "Exited"], autopct="%0.2f"
    )
    plt.savefig(REPORTS_DIR / "exited_pie.png")
    plt.close()

    print(f"Graphiques enregistrés dans {REPORTS_DIR}")
