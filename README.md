# mlflow-pymc

MLflow experiment tracking for PyMC models. Call `mlflow_pymc.autolog()` once
and every subsequent `pm.sample()` logs its parameters, metrics, and posterior
into the active MLflow run — no custom callbacks or logging code needed.

## Quickstart

```python
import mlflow
import pymc as pm

import mlflow_pymc

mlflow_pymc.autolog()

with pm.Model() as model:
    mu = pm.Normal("mu", 0.0, 1.0)
    sigma = pm.HalfNormal("sigma", 1.0)
    obs = pm.Normal("obs", mu, sigma, observed=[0.1, -0.2, 0.3])

    with mlflow.start_run():
        idata = pm.sample(100, tune=100, chains=2)
```

Open the MLflow UI (`mlflow ui`) to see the run: sampler metrics such as
divergences and diagnostics, the model graph, and the full posterior trace as
artifacts.

## Installation

```bash
pip install mlflow-pymc
```

## License

Apache-2.0. Portions of this package are adapted from `pymc_marketing.mlflow`
(Apache-2.0), Copyright The PyMC Labs Developers.

TODO: full documentation (API reference, what gets logged, Nutpie support)
lands with the docs milestone (#9).
