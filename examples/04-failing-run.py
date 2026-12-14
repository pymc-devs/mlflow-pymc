"""A deliberately failing run, and the error artifact it leaves behind.

The data contains negative values, which a Gamma likelihood cannot
accommodate, so `pm.sample` raises before drawing anything. With
`mlflow_pymc.autolog()` in effect, the traceback is logged to the MLflow run
as `sample-error.txt` *before* the error is re-raised — so the failed run is
inspectable in the UI instead of being a mystery:

    python examples/04-failing-run.py

This example catches the (expected) exception so the script exits cleanly;
the traceback is already on the run regardless.
"""

import mlflow
import numpy as np
import pymc as pm
from pymc.exceptions import SamplingError

import mlflow_pymc

seed = sum(map(ord, "A failing PyMC model"))
rng = np.random.default_rng(seed)
n = 100
# Negative values ahead — on purpose
data = rng.normal(2.5, 3.5, size=n)

# The only MLflow related setup
mlflow_pymc.autolog()

mlflow.set_tracking_uri("sqlite:///mlruns.db")
mlflow.set_experiment("04-failing-run")

with mlflow.start_run():
    mlflow.log_param("likelihood", "gamma")
    mlflow.log_param("data", "normal(2.5, 3.5) — can be negative")

    with pm.Model() as model:
        mu = pm.HalfNormal("mu", sigma=1)
        sigma = pm.HalfNormal("sigma", sigma=1)
        pm.Gamma("obs", alpha=mu, beta=sigma, observed=data)

    try:
        pm.sample(model=model, draws=100, tune=100)
    except SamplingError:
        # Expected: Gamma cannot assign positive density to the negative
        # observations. Autologging already logged the traceback to the
        # run as `sample-error.txt` before re-raising.
        print()
        print("Sampling failed as expected (Gamma likelihood, negative data).")
        print("Open the run in the MLflow UI and check the `sample-error.txt`")
        print("artifact to see the logged traceback.")
