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

That is ordinary PyMC code. Autologging only adds bookkeeping around
`pm.sample`; the model, the sampling call, and the returned `InferenceData`
are unchanged.

Open the MLflow UI (`mlflow ui`) to see the run: sampler metrics such as
divergences and diagnostics, the model graph, an ArviZ summary, and the full
posterior trace as artifacts.

## What gets logged

With `mlflow_pymc.autolog()` in effect, each `pm.sample()` call records:

- **Sampler setup** — the `nuts_sampler` in use, tuning steps and draws.
- **Model information** — the model graph, the model type, and the data the
  model was built from.
- **Sampler diagnostics** — total divergences, sampling time, time per draw.
- **An ArviZ summary** — `summary.html` with `r_hat` and per-variable stats.
- **The full posterior** — the `InferenceData` object as a NetCDF artifact.
- **Failures** — if sampling raises, the traceback is logged as an artifact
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

## Local tracking guide

Everything below works with nothing installed beyond the package itself: one
SQLite file holds the tracking data and a local folder holds the artifacts.

### No-server workflow

Point MLflow at a SQLite file, run your experiments, browse afterwards — no
server needs to be running while you sample:

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlruns.db")
mlflow.set_experiment("my-experiment")

with mlflow.start_run():
    ...
```

Runs, params, and metrics go into `mlruns.db`; artifacts land in `./mlruns/`.
When you are ready to look at the results, start the UI against the same
file:

```bash
mlflow ui --backend-store-uri sqlite:///mlruns.db --port 5001
```

> **macOS port 5000 gotcha.** MLflow's default port 5000 collides with the
> AirPlay Receiver on macOS, which answers `localhost` requests over IPv6
> with a 403 before MLflow's IPv4-only listener is ever reached. Either turn
> AirPlay Receiver off (System Settings → General → AirDrop & Handoff) or,
> simpler, pass `--port 5001`.

### Local server

A server is useful when several processes or terminals share one view, or
when you want the artifact-serving proxy:

```bash
mlflow server \
    --backend-store-uri sqlite:///mlruns.db \
    --default-artifact-root ./mlruns \
    --port 5001
```

- The UI is at <http://127.0.0.1:5001>. The server binds to localhost only;
  add `--host 0.0.0.0` to expose it beyond your machine.
- Scripts can write to the same SQLite file directly (as above) while the
  server is up — both sides read and write `mlruns.db`, so runs started
  before the server show up in it too. Alternatively point clients at the
  server with `export MLFLOW_TRACKING_URI=http://127.0.0.1:5001`.

### Pruning a sandbox

Deleting a run in the UI (or `mlflow experiments delete`) only *soft-deletes*
it — the rows and artifacts stay on disk. To reclaim space in a throwaway
setup:

```bash
# 1. stop the server first: SQLite allows a single writer, and running gc
#    against a live server can fail with "database is locked"
# 2. hard-delete everything that was soft-deleted
mlflow gc --tracking-uri sqlite:///mlruns.db --backend-store-uri sqlite:///mlruns.db
```

Useful variations:

- `--older-than 7d` — only garbage-collect runs deleted more than 7 days ago
- `--experiment-ids 1,2` — restrict to specific experiments
- `--run-ids <id>,<id>` — restrict to specific runs

For a complete reset of the sandbox (tracking database **and** artifacts):

```bash
rm -rf mlruns mlruns.db
```

SQLite is the right backend for this local-iteration workflow. For anything
longer lived or multi-user, use a real database server (e.g. Postgres) as
the backend store instead.

## Examples

The [`examples/`](./examples/) directory has a small, self-contained set
modeled on the workflow in
[pymc-mlflow-example](https://github.com/williambdean/pymc-mlflow-example):

| Script | What it shows |
| --- | --- |
| [`01-plain-mlflow.py`](./examples/01-plain-mlflow.py) | Plain MLflow logging — params, metrics, artifacts — without PyMC. |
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
  build convergence claims on mock output** — it is for checking that the
  logging is wired up, not for judging the model.

The `05-mock-sampling.py` example shows the full recipe, and
`pymc.testing.mock_sample_setup_and_teardown` provides the same trick as a
pytest fixture for test suites.

## License

Apache-2.0. Portions of this package are adapted from `pymc_marketing.mlflow`
(Apache-2.0), Copyright The PyMC Labs Developers.
