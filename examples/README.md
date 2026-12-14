# Examples

A small, self-contained set of scripts showing how to track PyMC models with
MLflow, from raw MLflow calls up to full autologging. Run them from the
repository root:

```bash
python examples/01-plain-mlflow.py
python examples/02-pymc-manual-logging.py
python examples/03-autolog-grid.py nutpie normal
python examples/04-failing-run.py
python examples/05-mock-sampling.py
```

Every script points MLflow at `sqlite:///mlruns.db` (created on first use in
the current directory) and writes artifacts to `./mlruns/`. No server needs
to be running while the scripts execute — start the UI afterwards to browse:

```bash
mlflow ui --backend-store-uri sqlite:///mlruns.db --port 5001
```

Port 5001 avoids the macOS AirPlay Receiver that occupies port 5000; see the
[README](../README.md#local-server) for details.

Each script uses its own MLflow experiment, so the runs stay grouped in the
UI:

| Script | Experiment | Requires |
| --- | --- | --- |
| [01-plain-mlflow.py](./01-plain-mlflow.py) | `01-plain-mlflow` | matplotlib |
| [02-pymc-manual-logging.py](./02-pymc-manual-logging.py) | `02-pymc-manual-logging` | PyMC, ArviZ |
| [03-autolog-grid.py](./03-autolog-grid.py) | `03-autolog-grid` | PyMC, ArviZ, (optional) nutpie or numpyro |
| [04-failing-run.py](./04-failing-run.py) | `04-failing-run` | PyMC |
| [05-mock-sampling.py](./05-mock-sampling.py) | `05-mock-sampling` | PyMC |

## The grid (`03-autolog-grid.py`)

The script takes a sampler and a likelihood and runs one autologged fit:

```bash
python examples/03-autolog-grid.py <nuts_sampler> <likelihood> [--mock]
```

- `nuts_sampler`: one of `pymc`, `nutpie`, `numpyro`. Choosing `pymc`
  additionally attaches a callback that logs sampler stats and parameter
  values every 100 draws.
- `likelihood`: one of `normal`, `student_t`, `gamma`. The data is strictly
  positive, so all three complete.
- `--mock`: swap in `pymc.testing.mock_sample` instead of actually sampling
  (see [05](./05-mock-sampling.py)).

Run a spread of combinations to compare them side by side in the UI:

```bash
for sampler in pymc nutpie numpyro; do
    for likelihood in normal student_t gamma; do
        python examples/03-autolog-grid.py "$sampler" "$likelihood"
    done
done
```

Depending on which optional samplers you have installed, some combinations
may not be available; the script exits with an error saying which.

## Resetting the sandbox

The scripts never delete anything, so `mlruns.db` and `mlruns/` grow as you
rerun. To start over:

```bash
rm -rf mlruns mlruns.db
```

To reclaim space after deleting runs in the UI (soft deletes), use
`mlflow gc` — stop the server first, since SQLite allows a single writer:

```bash
mlflow gc --tracking-uri sqlite:///mlruns.db --backend-store-uri sqlite:///mlruns.db
```

See the [README](../README.md#pruning-a-sandbox) for the full recipe.
