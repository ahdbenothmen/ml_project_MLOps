from prefect import serve

from pipeline_prefect import all_flow, train_flow, evaluate_flow, code_flow


if __name__ == "__main__":
    all_deploy = all_flow.to_deployment(
        name="ml-pipeline-all",
        cron="0 2 * * *",  # tous les jours à 02:00
        tags=["full-pipeline", "mlops"],
    )
    train_deploy = train_flow.to_deployment(
        name="ml-pipeline-train",
        tags=["training", "mlops"],
    )
    evaluate_deploy = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate",
        tags=["evaluation", "mlops"],
    )
    code_deploy = code_flow.to_deployment(
        name="ml-pipeline-code",
        cron="0 1 * * *",  # tous les jours à 01:00
        tags=["code-quality", "mlops"],
    )

    serve(all_deploy, train_deploy, evaluate_deploy, code_deploy)
