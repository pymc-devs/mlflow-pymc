# mlflow-pymc

MLflow experiment tracking for PyMC models. Call `mlflow_pymc.autolog()` once
and every subsequent `pm.sample()` logs its parameters, metrics, and posterior
into the active MLflow run, with no custom callbacks or logging code needed.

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
        idata = pm.sample(100, tune=100, chains=1)
```

That is ordinary PyMC code. Autologging only adds bookkeeping around
`pm.sample`; the model, the sampling call, and the returned `InferenceData`
are unchanged.

Open the MLflow UI (`mlflow ui`) to see the run: sampler metrics such as
divergences and diagnostics, the model graph, an ArviZ summary, and the full
posterior trace as artifacts.

## What gets logged

With `mlflow_pymc.autolog()` in effect, each `pm.sample()` call records:

- **Sampler setup**: the `nuts_sampler` in use, tuning steps and draws.
- **Model information**: the model graph, the model type, and the data the
  model was built from.
- **Sampler diagnostics**: total divergences, sampling time, time per draw.
- **Convergence metrics**: `rhat_max`, `ess_bulk_min`, and `ess_tail_min`
  from the ArviZ summary, so runs can be sorted and filtered by
  convergence in the MLflow UI.
- **An ArviZ summary**: `summary.html` with `r_hat` and per-variable stats.
- **The full posterior**: the `InferenceData` object as a NetCDF artifact.
- **Failures**: if sampling raises, the traceback is logged as an artifact
  before the error is re-raised, so the failed run stays inspectable in the
  UI.

For live progress during long runs, two opt-in callbacks log metrics while
the sampler is still working: `create_log_callback` for the built-in PyMC
sampler (invoked once per draw) and `create_nutpie_log_callback` for
[`nutpie.sample`](https://github.com/pymc-devs/nutpie) (invoked periodically
from a background thread).

## Installation

```bash
pip install mlflow-pymc
```

## Local tracking

The simplest setup needs nothing beyond the package itself: one SQLite file
holds the tracking data and a local folder holds the artifacts, with no
server running while you sample:

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlruns.db")
mlflow.set_experiment("my-experiment")

with mlflow.start_run():
    ...
```

Run `mlflow ui` afterwards to browse the runs. For running a real tracking
server (shared state across processes, artifact-serving proxy, other backend
stores), see [the MLflow tracking server guide][tracking-server], and for
reclaiming space after deleting runs see [`mlflow gc`][mlflow-gc].

[tracking-server]: https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/
[mlflow-gc]: https://mlflow.org/docs/latest/api_reference/cli.html#mlflow-gc

## Examples

The [`examples/`](./examples/) directory has a small, self-contained set of
scripts that goes from raw MLflow calls up to full autologging:

| Script | What it shows |
| --- | --- |
| [`01-plain-mlflow.py`](./examples/01-plain-mlflow.py) | Plain MLflow logging: params, metrics, artifacts, without PyMC. |
| [`02-pymc-manual-logging.py`](./examples/02-pymc-manual-logging.py) | Logging a PyMC fit by hand: sampling params, `r_hat`, summary and model text. |
| [`03-autolog-grid.py`](./examples/03-autolog-grid.py) | Autologging across samplers and likelihoods, one run per combination, for side-by-side comparison in the UI. |
| [`04-failing-run.py`](./examples/04-failing-run.py) | A deliberately failing run and the error artifact autologging leaves behind. |
| [`05-mock-sampling.py`](./examples/05-mock-sampling.py) | The `pymc.testing.mock_sample` trick for iterating on logging without sampling. |

Each script writes to its own MLflow experiment in `mlruns.db`. Run them
from the repository root so the database and artifacts land in one place:

```bash
python examples/01-plain-mlflow.py
python examples/02-pymc-manual-logging.py
python examples/03-autolog-grid.py nutpie normal
python examples/04-failing-run.py
python examples/05-mock-sampling.py
```

## Fast iteration without sampling

Real sampling makes every logging mistake cost minutes. `pymc.testing.mock_sample`
swaps `pm.sample` for prior-predictive draws, so autolog wiring failures
surface in seconds instead of after a long sampling run:

```python
import pymc as pm
import pymc.testing

import mlflow_pymc

mlflow_pymc.autolog()
pm.sample = pymc.testing.mock_sample
```

Two details matter:

- By default the mocked result has **no `sample_stats` group**, and
  diagnostic logging needs one. Pass creators for the stats you care about:

  ```python
  import numpy as np
  from functools import partial

  mock = partial(
      pymc.testing.mock_sample,
      sample_stats={"diverging": lambda size: np.zeros(size)},
  )
  pm.sample = mock
  ```

- The mocked chains are identical copies of a single prior draw. **Never
  build convergence claims on mock output**; it is for checking that the
  logging is wired up, not for judging the model.

The `05-mock-sampling.py` example shows the full recipe, and
`pymc.testing.mock_sample_setup_and_teardown` provides the same trick as a
pytest fixture for test suites.

## Releasing

Releases are tag-driven: push a `vX.Y.Z` tag on `main` and everything
else is automatic. The package version comes from the tag
(hatch-vcs), the auto-release workflow creates the GitHub release
with generated notes, and the PyPI workflow then builds and uploads
to PyPI via trusted publishing (the one-time pending-publisher
registration for the `release` environment is documented in
`.github/workflows/pypi.yml`).

## License

Apache-2.0. Portions of this package are adapted from `pymc_marketing.mlflow`
(Apache-2.0), Copyright The PyMC Labs Developers.
