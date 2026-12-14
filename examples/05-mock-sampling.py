"""Iterating on logging without sampling: `pymc.testing.mock_sample`.

Real sampling makes every logging mistake cost minutes.
`pymc.testing.mock_sample` replaces `pm.sample` with prior-predictive draws,
so the whole autologging pipeline runs end to end in seconds:

    python examples/05-mock-sampling.py

Two caveats to keep in mind:

- By default the mocked result has **no `sample_stats` group**, and
  diagnostic logging needs one. Pass creators for the stats you care about
  (this example injects `diverging`).
- The mocked chains are identical copies of a single prior draw. Mock output
  is for checking that logging is wired up — **never** for convergence
  claims or model judgment.

For test suites, `pymc.testing.mock_sample_setup_and_teardown` wraps the
same swap as a pytest fixture:

    import pytest
    from pymc.testing import mock_sample_setup_and_teardown

    mock_pymc_sample = pytest.fixture(scope="module")(mock_sample_setup_and_teardown)

    def test_logging(mock_pymc_sample):
        with pm.Model() as model:
            pm.Normal("x", 0, 1)
            idata = pm.sample()  # mock sampling under the hood
"""

from functools import partial

import mlflow
import numpy as np
import pymc as pm
import pymc.testing

import mlflow_pymc

seed = sum(map(ord, "Mock sampling for fast iteration"))
rng = np.random.default_rng(seed)
n = 100
data = rng.normal(2.5, 3.5, size=n)

with pm.Model() as model:
    mu = pm.Normal("mu", 0.0, 1.0)
    sigma = pm.HalfNormal("sigma", 1.0)
    pm.Normal("obs", mu, sigma, observed=data)

# The only MLflow related setup
mlflow_pymc.autolog()

mlflow.set_tracking_uri("sqlite:///mlruns.db")
mlflow.set_experiment("05-mock-sampling")

# Swap in the mock. Inject `diverging` (all zeros) so the diagnostic
# logging has a sample_stats group to read.
pm.sample = partial(
    pymc.testing.mock_sample,
    sample_stats={"diverging": lambda size: np.zeros(size)},
)

with mlflow.start_run():
    mlflow.log_param("mock", True)
    idata = pm.sample(model=model, chains=2)

print()
print("Mocked run logged. Chains are identical prior draws — useful for")
print("checking the logging, not for judging the model.")
