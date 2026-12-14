"""Autologging across samplers and likelihoods, one run per combination.

Run the same model grid through `mlflow_pymc.autolog()` — a sampler and a
likelihood per run — and compare the runs side by side in the MLflow UI:

    python examples/03-autolog-grid.py <nuts_sampler> <likelihood> [--mock]

- `nuts_sampler`: one of `pymc`, `nutpie`, `numpyro`. Choosing `pymc`
  additionally attaches a callback that logs sampler stats and parameter
  values every 100 draws.
- `likelihood`: one of `normal`, `student_t`, `gamma`. The data is strictly
  positive so every likelihood completes; the deliberately *failing* run
  lives in [04-failing-run.py](./04-failing-run.py).
- `--mock`: swap in `pymc.testing.mock_sample` instead of actually sampling,
  to iterate on the logging wiring in seconds
  (see [05-mock-sampling.py](./05-mock-sampling.py)).

Each invocation logs one MLflow run to the `03-autolog-grid` experiment;
loop over combinations to fill out the grid (see examples/README.md).
"""

import argparse

import mlflow
import numpy as np
import pymc as pm
import pymc.testing

import mlflow_pymc

parser = argparse.ArgumentParser()
parser.add_argument(
    "nuts_sampler",
    type=str,
    choices=["pymc", "nutpie", "numpyro"],
    help="NUTS sampler to use.",
)
parser.add_argument(
    "likelihood",
    type=str,
    choices=["normal", "student_t", "gamma"],
    help="Likelihood to use.",
)
parser.add_argument(
    "--mock",
    action="store_true",
    help="Use mock sampling instead of actual sampling.",
)

if __name__ == "__main__":
    # Generate strictly positive data (a LogNormal), so the gamma
    # likelihood is a valid choice too.
    seed = sum(map(ord, "Autolog grid"))
    rng = np.random.default_rng(seed)
    n = 100
    data = rng.lognormal(mean=0.5, sigma=0.5, size=n)

    args = parser.parse_args()

    def define_model(likelihood: str, data: np.ndarray) -> pm.Model:
        coords = {"idx": np.arange(data.size)}
        with pm.Model(coords=coords) as model:
            mu = pm.Normal("mu", mu=0, sigma=1)
            sigma = pm.HalfNormal("sigma", sigma=1)

            if likelihood == "normal":
                pm.Normal("obs", mu=mu, sigma=sigma, observed=data, dims="idx")
            elif likelihood == "student_t":
                nu = pm.Exponential("nu", lam=1 / 30)
                pm.StudentT("obs", mu=mu, sigma=sigma, nu=nu, observed=data, dims="idx")
            else:  # gamma
                pm.Gamma("obs", alpha=mu, beta=sigma, observed=data, dims="idx")

        return model

    # The only MLflow related setup
    mlflow_pymc.autolog()

    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment("03-autolog-grid")

    sample_kwargs: dict = {"nuts_sampler": args.nuts_sampler}

    if args.mock:
        # Same swap as 05-mock-sampling.py, with `diverging` injected so
        # diagnostic logging has a sample_stats group to read.
        sample_kwargs["sample_stats"] = {
            "diverging": lambda size: np.zeros(size),
        }
        pm.sample = pymc.testing.mock_sample

    # The per-draw callback only works with the built-in "pymc" sampler
    if args.nuts_sampler == "pymc":
        sample_kwargs["callback"] = mlflow_pymc.create_log_callback(
            stats=["energy", "model_logp", "step_size"],
            parameters=["mu", "sigma_log__"],
            take_every=100,
        )

    with mlflow.start_run():
        mlflow.log_param("mock", args.mock)
        model = define_model(args.likelihood, data)
        idata = pm.sample(model=model, **sample_kwargs)
