"""Logging a PyMC fit to MLflow by hand.

What is worth logging about a PyMC fit?

- The sampling configuration (draws, tune, chains, sampler)
- Model information
- Diagnostics such as `r_hat`
- A summary table and the model itself as artifacts

Autologging ([03](./03-autolog-grid.py)) does all of this for you; this
example spells it out so you can see what it is doing underneath, and to
serve as a template when you want full control.

Run from the repository root:

    python examples/02-pymc-manual-logging.py
"""

import os

import arviz as az
import mlflow
import numpy as np
import pymc as pm

# Point to the tracking backend and experiment
mlflow.set_tracking_uri("sqlite:///mlruns.db")
experiment_name = "02-pymc-manual-logging"
mlflow.set_experiment(experiment_name)

# Generate data from a Normal(2.5, 3.5)
seed = sum(map(ord, "Logging PyMC model"))
rng = np.random.default_rng(seed)
n = 100
data = rng.normal(2.5, 3.5, size=n)


def define_model(data: np.ndarray) -> pm.Model:
    coords = {"idx": np.arange(data.size)}
    with pm.Model(coords=coords) as model:
        mu = pm.Normal("mu", mu=0, sigma=1)
        sigma = pm.HalfNormal("sigma", sigma=1)

        observed = pm.Data("data", data, dims="idx")
        pm.Normal("obs", mu=mu, sigma=sigma, observed=observed, dims="idx")

    return model


# The sampling configuration is worth logging as parameters
tune = 500
draws = 1000
chains = 2

mlflow.start_run()

mlflow.log_param("tune", tune)
mlflow.log_param("draws", draws)
mlflow.log_param("chains", chains)

with define_model(data=data) as model:
    idata = pm.sample(
        draws=draws,
        tune=tune,
        chains=chains,
    )

    # Diagnostics: worst r_hat across all variables as a metric
    df_summary = az.summary(idata)
    mlflow.log_metric("max_r_hat", df_summary["r_hat"].max())

    # Artifacts: the summary table and the model itself
    summary_file = "summary.csv"
    df_summary.reset_index().to_csv(summary_file)
    mlflow.log_artifact(summary_file)
    os.remove(summary_file)

    mlflow.log_text(
        model.str_repr(),
        "model.txt",
    )

mlflow.end_run()
