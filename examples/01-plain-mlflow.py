"""Plain MLflow logging, without PyMC.

The building blocks every later example uses:

1. Point to a tracking backend (a local SQLite file here)
2. Point to an experiment
3. Start a run
4. Log parameters
5. Log metrics
6. Log artifacts

Nothing here is PyMC specific — this is the baseline MLflow workflow.

Run from the repository root:

    python examples/01-plain-mlflow.py
"""

import mlflow

# Point to the tracking backend: a SQLite file in the current directory.
# No server needs to be running; browse the results afterwards with
# `mlflow ui --backend-store-uri sqlite:///mlruns.db`.
mlflow.set_tracking_uri("sqlite:///mlruns.db")

# Point to an experiment (created on first use)
experiment_name = "01-plain-mlflow"
mlflow.set_experiment(experiment_name=experiment_name)


# Start a run (`with` ends it)
with mlflow.start_run(
    description="Plain MLflow logging: params, metrics, artifacts",
    log_system_metrics=True,
) as run:
    # Parameters describe the configuration of the run
    mlflow.log_param("configuration", "something")
    mlflow.log_param("model-complexity", 9000)
    mlflow.log_param("tune", 1000)

    # Run some code — here just a placeholder

    # Metrics record outcomes
    mlflow.log_metric("model-performance", 0.99)

    # Artifacts hold anything worth keeping around
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [3, 2, 1])
    ax.set(xlabel="x", ylabel="y", title="Some plot")
    mlflow.log_figure(fig, "figure.png")

    mlflow.log_text("This is some text", "text.txt")

print(f"Logged run {run.info.run_id} to experiment {experiment_name!r}")
