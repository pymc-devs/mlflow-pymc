#   Copyright 2022 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
import logging
import threading
import time
from types import SimpleNamespace

import mlflow
import numpy as np
import pymc as pm
import pytest
from conftest import rng
from mlflow.client import MlflowClient
from pymc.backends.base import IBaseTrace

from mlflow_pymc import create_log_callback, create_nutpie_log_callback
from mlflow_pymc.callbacks import logger as callbacks_logger


def _metric_history(run_id: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    history = sorted(
        MlflowClient().get_metric_history(run_id, key), key=lambda m: m.step
    )
    return np.array([m.step for m in history]), np.array([m.value for m in history])


def test_callback_raises() -> None:
    match = r"At least one of"
    with pytest.raises(ValueError, match=match):
        create_log_callback()


def test_logging_callback(model_with_likelihood) -> None:
    mlflow.set_experiment("mlflow-pymc-test-suite-logging-callback")

    callback = create_log_callback(
        stats=["energy"],
        parameters=["mu"],
        take_every=10,
    )
    with mlflow.start_run() as run:
        pm.sample(
            model=model_with_likelihood,
            draws=100,
            tune=1,
            chains=2,
            callback=callback,
        )

    assert mlflow.active_run() is None

    run_id = run.info.run_id
    client = MlflowClient()

    for chain in [0, 1]:
        for value in ["energy", "mu"]:
            history = client.get_metric_history(run_id, f"chain_{chain}/{value}")
            assert len(history) == 10


def test_logging_callback_logs_constrained_values(model_with_likelihood) -> None:
    # `sigma` is a HalfNormal, so it is sampled as `sigma_log__`. The metric
    # named `sigma` must hold sigma itself, not its log.
    mlflow.set_experiment("mlflow-pymc-test-suite-log-constrained-values")

    tune = 100
    callback = create_log_callback(parameters=["mu", "sigma"], take_every=10)
    with mlflow.start_run() as run:
        idata = pm.sample(
            model=model_with_likelihood,
            draws=100,
            tune=tune,
            chains=1,
            callback=callback,
        )

    for name in ["mu", "sigma"]:
        steps, values = _metric_history(run.info.run_id, f"chain_0/{name}")
        assert len(values) == 10
        assert np.unique(values).size > 1
        expected = idata.posterior[name].sel(chain=0).values[steps - tune]
        np.testing.assert_allclose(values, expected)


def test_logging_callback_logs_other_transforms_and_deterministics() -> None:
    mlflow.set_experiment("mlflow-pymc-test-suite-log-other-transforms")

    with pm.Model() as model:
        p = pm.Beta("p", alpha=2, beta=2)  # sampled as `p_logodds__`
        b = pm.Uniform("b", lower=-3, upper=7)  # sampled as `b_interval__`
        pm.Deterministic("scaled_p", 10 * p)
        pm.Normal("obs", mu=b * p, sigma=1, observed=rng.normal(size=10))

    tune = 100
    parameters = ["p", "b", "scaled_p"]
    callback = create_log_callback(parameters=parameters, take_every=10)
    with mlflow.start_run() as run:
        idata = pm.sample(model=model, draws=50, tune=tune, chains=1, callback=callback)

    for name in parameters:
        steps, values = _metric_history(run.info.run_id, f"chain_0/{name}")
        assert len(values) == 5
        assert np.unique(values).size > 1
        expected = idata.posterior[name].sel(chain=0).values[steps - tune]
        np.testing.assert_allclose(values, expected)


def test_logging_callback_explicit_transformed_name(model_with_likelihood) -> None:
    # Passing the sampler's value var name logs the unconstrained value.
    mlflow.set_experiment("mlflow-pymc-test-suite-log-transformed-name")

    tune = 100
    callback = create_log_callback(parameters=["sigma_log__"], take_every=10)
    with mlflow.start_run() as run:
        idata = pm.sample(
            model=model_with_likelihood,
            draws=100,
            tune=tune,
            chains=1,
            callback=callback,
        )

    steps, values = _metric_history(run.info.run_id, "chain_0/sigma_log__")
    assert len(values) == 10
    assert np.unique(values).size > 1
    expected = np.log(idata.posterior["sigma"].sel(chain=0).values[steps - tune])
    np.testing.assert_allclose(values, expected)


class _TraceWithoutRecordedDraws(IBaseTrace):
    """Like ``ZarrChain``, keeps the unimplemented ``__len__`` and ``point``."""


def test_logging_callback_falls_back_to_draw_point(mocker) -> None:
    log_metrics = mocker.patch.object(mlflow, "log_metrics")
    callback = create_log_callback(parameters=["mu", "sigma_log__"], take_every=1)
    draw = SimpleNamespace(
        chain=0,
        draw_idx=3,
        tuning=False,
        stats=[{}],
        point={"mu": 0.5, "sigma_log__": -1.0},
    )

    callback(_TraceWithoutRecordedDraws(), draw)

    log_metrics.assert_called_once_with(
        {"chain_0/mu": 0.5, "chain_0/sigma_log__": -1.0}, step=3
    )


def test_logging_callback_stats_only_does_not_read_trace(mocker) -> None:
    log_metrics = mocker.patch.object(mlflow, "log_metrics")
    callback = create_log_callback(stats=["energy"], take_every=1)
    trace = mocker.MagicMock()
    draw = SimpleNamespace(
        chain=0,
        draw_idx=2,
        tuning=False,
        stats=[{"energy": 1.5}],
        point={"mu": 0.0},
    )

    callback(trace, draw)

    log_metrics.assert_called_once_with({"chain_0/energy": 1.5}, step=2)
    trace.point.assert_not_called()


def test_logging_callback_unknown_parameter_raises() -> None:
    callback = create_log_callback(parameters=["nope"], take_every=1)
    draw = SimpleNamespace(
        chain=0,
        draw_idx=0,
        tuning=False,
        stats=[{}],
        point={"mu": 0.0, "sigma_log__": 0.0},
    )

    with pytest.raises(KeyError, match=r"'nope' not found in the recorded draw"):
        callback(_TraceWithoutRecordedDraws(), draw)


def _draw(chain=0, draw_idx=0, tuning=False, stats=None, point=None):
    return SimpleNamespace(
        chain=chain,
        draw_idx=draw_idx,
        tuning=tuning,
        stats=[stats or {}],
        point=point or {},
    )


def test_logging_callback_logs_cumulative_divergences(mocker) -> None:
    """`divergences` is passed through as-is: pymc already counts them."""
    log_metrics = mocker.patch.object(mlflow, "log_metrics")
    callback = create_log_callback(stats=["divergences"], take_every=2)
    trace = mocker.MagicMock()

    for idx, divergences in enumerate([0.0, 0.0, 1.0, 2.0, 2.0, 3.0]):
        callback(trace, _draw(draw_idx=idx, stats={"divergences": divergences}))

    assert log_metrics.call_args_list == [
        mocker.call({"chain_0/divergences": 0.0}, step=0),
        mocker.call({"chain_0/divergences": 1.0}, step=2),
        mocker.call({"chain_0/divergences": 2.0}, step=4),
    ]


def test_logging_callback_take_every_bounds_the_writes(mocker) -> None:
    """The number of store writes follows `take_every`, not the draw count."""
    log_metrics = mocker.patch.object(mlflow, "log_metrics")
    callback = create_log_callback(stats=["divergences", "step_size"], take_every=100)
    trace = mocker.MagicMock()

    for idx in range(1000):
        callback(
            trace,
            _draw(draw_idx=idx, stats={"divergences": 1.0, "step_size": 0.1}),
        )

    # 10 draws on the grid, each one batched write of 2 metrics.
    assert log_metrics.call_count == 10


def test_logging_callback_rebase_steps(mocker) -> None:
    """Post-tuning draws are logged starting at step 0."""
    log_metrics = mocker.patch.object(mlflow, "log_metrics")
    callback = create_log_callback(
        stats=["energy"],
        rebase_steps=True,
        take_every=2,
    )
    trace = mocker.MagicMock()

    # Tuning draws are skipped, but still set each chain's offset.
    for idx in range(3):
        callback(trace, _draw(draw_idx=idx, tuning=True, stats={"energy": 9.0}))
    for idx in range(3, 10):
        callback(trace, _draw(draw_idx=idx, stats={"energy": 1.0}))

    # The grid sits on the rebased axis: steps 0, 2, 4, 6.
    assert log_metrics.call_args_list == [
        mocker.call({"chain_0/energy": 1.0}, step=0),
        mocker.call({"chain_0/energy": 1.0}, step=2),
        mocker.call({"chain_0/energy": 1.0}, step=4),
        mocker.call({"chain_0/energy": 1.0}, step=6),
    ]


def test_logging_callback_step_not_rebased_by_default(mocker) -> None:
    """By default the raw draw_idx is kept, so the axis still counts tuning."""
    log_metrics = mocker.patch.object(mlflow, "log_metrics")
    callback = create_log_callback(stats=["energy"], take_every=1)
    trace = mocker.MagicMock()

    for idx in range(3):
        callback(trace, _draw(draw_idx=idx, tuning=True, stats={"energy": 9.0}))
    callback(trace, _draw(draw_idx=3, stats={"energy": 1.0}))

    log_metrics.assert_called_once_with({"chain_0/energy": 1.0}, step=3)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"stats": ["energy"], "rebase_steps": True, "exclude_tuning": False},
            "requires `exclude_tuning=True`",
        ),
    ],
)
def test_logging_callback_invalid_arguments(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        create_log_callback(**kwargs)


class _Chain:
    """Stand-in for `nutpie.ChainProgress`."""

    def __init__(
        self,
        finished_draws=100,
        total_draws=1000,
        tuning=False,
        divergences=0,
        step_size=0.1,
        latest_num_steps=7,
        total_num_steps=70,
        runtime_ms=1500.0,
    ):
        self.finished_draws = finished_draws
        self.total_draws = total_draws
        self.tuning = tuning
        self.divergences = divergences
        self.step_size = step_size
        self.latest_num_steps = latest_num_steps
        self.total_num_steps = total_num_steps
        self.runtime_ms = runtime_ms


def _nutpie_rows(client):
    """Flatten the batched writes into (key, value, step) tuples."""
    rows = []
    for call in client.return_value.log_batch.call_args_list:
        rows.extend((m.key, m.value, m.step) for m in call.kwargs["metrics"])
    return rows


def test_nutpie_callback_logs_chain_progress(mocker) -> None:
    """Stats are logged per chain at `finished_draws`, keyed like the pymc path."""
    client = mocker.patch.object(mlflow.tracking, "MlflowClient")

    callback = create_nutpie_log_callback(
        stats=["divergences", "step_size"],
        run_id="run-1",
        min_interval=0.0,
    )
    callback([_Chain(finished_draws=300, divergences=4), _Chain(finished_draws=250)])

    assert _nutpie_rows(client) == [
        ("chain_0/divergences", 4.0, 300),
        ("chain_0/step_size", 0.1, 300),
        ("chain_1/divergences", 0.0, 250),
        ("chain_1/step_size", 0.1, 250),
    ]


def test_nutpie_callback_repeats_unchanged_values(mocker) -> None:
    """Unchanged values are logged again: a counter that never moves until a
    bust otherwise looks like a chain that stopped."""
    client = mocker.patch.object(mlflow.tracking, "MlflowClient")
    callback = create_nutpie_log_callback(
        stats=["divergences"], run_id="r", min_interval=0.0
    )

    callback([_Chain(divergences=2)])
    callback([_Chain(divergences=2)])

    assert len(_nutpie_rows(client)) == 2
    assert client.return_value.log_batch.call_count == 2


def test_nutpie_callback_throttles_by_min_interval(mocker) -> None:
    """`min_interval` bounds the write rate; nutpie polls far more often."""
    client = mocker.patch.object(mlflow.tracking, "MlflowClient")
    callback = create_nutpie_log_callback(
        stats=["divergences"], run_id="r", min_interval=60000.0
    )

    for i in range(10):
        callback([_Chain(finished_draws=i, divergences=i)])

    assert client.return_value.log_batch.call_count == 1


def test_nutpie_callback_final_poll_is_not_throttled(mocker) -> None:
    """The poll that reports every chain finished is always logged.

    Otherwise a coarse `min_interval` would drop each chain's end state.
    """
    client = mocker.patch.object(mlflow.tracking, "MlflowClient")
    callback = create_nutpie_log_callback(
        stats=["divergences"], run_id="r", min_interval=60000.0
    )

    assert client.return_value.log_batch.call_count == 0
    # First poll writes and starts the clock.
    callback([_Chain(finished_draws=10, divergences=1)])
    assert client.return_value.log_batch.call_count == 1
    # Still inside the interval, and not finished: dropped.
    callback([_Chain(finished_draws=500, divergences=2)])
    assert client.return_value.log_batch.call_count == 1
    # Final poll, inside the interval: logged.
    callback([_Chain(finished_draws=1000, total_draws=1000, divergences=4)])

    rows = _nutpie_rows(client)
    assert rows == [
        ("chain_0/divergences", 1.0, 10),
        ("chain_0/divergences", 4.0, 1000),
    ]


def test_nutpie_callback_divergences_new_is_a_delta(mocker) -> None:
    """`divergences_new` marks only the polls where a burst happened.

    Repeated bursts of the same size each get their own point.
    """
    client = mocker.patch.object(mlflow.tracking, "MlflowClient")
    callback = create_nutpie_log_callback(
        stats=["divergences_new"],
        run_id="r",
        min_interval=0.0,
    )

    # Running total 0 -> 1 -> 2: two bursts of one divergence each.
    callback([_Chain(finished_draws=100, divergences=0)])
    callback([_Chain(finished_draws=200, divergences=1)])
    callback([_Chain(finished_draws=300, divergences=2)])

    assert _nutpie_rows(client) == [
        ("chain_0/divergences_new", 1.0, 200),
        ("chain_0/divergences_new", 1.0, 300),
    ]


def test_nutpie_callback_excludes_tuning(mocker) -> None:
    """Chains still tuning are skipped by default."""
    client = mocker.patch.object(mlflow.tracking, "MlflowClient")
    callback = create_nutpie_log_callback(
        stats=["divergences"], run_id="r", min_interval=0.0
    )

    callback([_Chain(tuning=True), _Chain(finished_draws=10)])

    assert [key for key, _, _ in _nutpie_rows(client)] == ["chain_1/divergences"]


def test_nutpie_callback_uses_active_run(mocker) -> None:
    """Without an explicit `run_id`, the active run is captured up front."""
    client = mocker.patch.object(mlflow.tracking, "MlflowClient")
    active_run = SimpleNamespace(info=SimpleNamespace(run_id="active-run"))
    mocker.patch.object(mlflow, "active_run", return_value=active_run)

    callback = create_nutpie_log_callback(stats=["divergences"], min_interval=0.0)
    callback([_Chain(divergences=1)])

    assert client.return_value.log_batch.call_args.args[0] == "active-run"


def test_nutpie_callback_requires_a_run(mocker) -> None:
    mocker.patch.object(mlflow, "active_run", return_value=None)

    with pytest.raises(ValueError, match="No active run"):
        create_nutpie_log_callback(stats=["divergences"])


def test_nutpie_callback_rejects_unknown_stats() -> None:
    with pytest.raises(ValueError, match="Unknown stats"):
        create_nutpie_log_callback(stats=["not_a_stat"], run_id="r")


def test_nutpie_callback_requires_a_stat() -> None:
    with pytest.raises(ValueError, match="At least one stat"):
        create_nutpie_log_callback(stats=[], run_id="r")


def test_nutpie_callback_swallows_and_logs_errors(mocker, caplog) -> None:
    """nutpie discards callback exceptions, so failures must be visible here.

    A failed round spends the interval, and only the first failure logs a
    full traceback.
    """
    client = mocker.patch.object(mlflow.tracking, "MlflowClient")
    client.return_value.log_batch.side_effect = RuntimeError("store is down")
    callback = create_nutpie_log_callback(
        stats=["divergences"], run_id="r", min_interval=0.0
    )

    with caplog.at_level(logging.DEBUG, logger=callbacks_logger.name):
        callback([_Chain(finished_draws=10, divergences=1)])
        callback([_Chain(finished_draws=20, divergences=2)])
        callback([_Chain(finished_draws=30, divergences=3)])

    # One traceback, not one per poll.
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    debugs = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(errors) == 1
    assert "store is down" in caplog.text
    # The two retries, bounded to one per interval.
    assert len(debugs) == 2


def test_nutpie_callback_take_every_bounds_the_writes(mocker) -> None:
    """`take_every` caps write rounds by draws, independently of poll rate."""
    client = mocker.patch.object(mlflow.tracking, "MlflowClient")
    callback = create_nutpie_log_callback(
        stats=["step_size"],
        run_id="r",
        min_interval=0.0,
        take_every=100,
    )

    # 1000 draws polled every 10, with a value that changes every poll.
    for idx in range(0, 1000, 10):
        callback([_Chain(finished_draws=idx, step_size=idx / 1000)])

    assert client.return_value.log_batch.call_count == 10


def test_nutpie_callback_take_every_does_not_throttle_bursts(mocker) -> None:
    """`divergences_new` is logged even between `take_every` marks."""
    client = mocker.patch.object(mlflow.tracking, "MlflowClient")
    callback = create_nutpie_log_callback(
        stats=["divergences_new"],
        run_id="r",
        min_interval=0.0,
        take_every=1000,
    )

    callback([_Chain(finished_draws=10, divergences=0)])
    callback([_Chain(finished_draws=20, divergences=3)])
    callback([_Chain(finished_draws=30, divergences=3)])

    assert _nutpie_rows(client) == [("chain_0/divergences_new", 3.0, 20)]


def test_nutpie_callback_step_counts_tuning_draws(mocker) -> None:
    """Steps are `finished_draws` counts: tuning included, 1-based side."""
    client = mocker.patch.object(mlflow.tracking, "MlflowClient")
    callback = create_nutpie_log_callback(
        stats=["divergences"], run_id="r", min_interval=0.0
    )

    callback([_Chain(finished_draws=1000, tuning=True, divergences=0)])
    callback([_Chain(finished_draws=1200, divergences=1)])

    assert _nutpie_rows(client) == [("chain_0/divergences", 1.0, 1200)]


def test_nutpie_callback_is_thread_safe(mocker) -> None:
    """nutpie calls the callback on a background thread; writes stay bounded.

    The mocked store is slow, so a missing lock would double-write: the
    rate check would pass in every thread before any of them commits.
    """
    client = mocker.patch.object(mlflow.tracking, "MlflowClient")

    def slow_batch(run_id, metrics):
        time.sleep(0.01)

    client.return_value.log_batch.side_effect = slow_batch
    callback = create_nutpie_log_callback(
        stats=["divergences"],
        run_id="r",
        min_interval=60000.0,
    )

    # Four chains reporting at once, the way several callbacks can land.
    barrier = threading.Barrier(4)

    def poll(chain_id):
        barrier.wait()
        callback([_Chain(finished_draws=100 + chain_id, divergences=chain_id)])

    threads = [threading.Thread(target=poll, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    # One round of writes only, not one round per thread.
    assert client.return_value.log_batch.call_count == 1


def test_nutpie_callback_against_a_real_sampler() -> None:
    """Cross-check the logged numbers against the trace nutpie returns.

    The callback reports what nuts-rs believes mid-run, the trace is written
    at the end, so agreeing on the divergence total is a real check on the
    progress contract rather than a restatement of the callback.
    """
    nutpie = pytest.importorskip("nutpie")

    # A funnel: cheap to sample, but it does diverge.
    model = pm.Model()
    with model:
        v = pm.Normal("v", 0, 3)
        pm.Normal("x", v, pm.math.exp(v / 2), shape=10)

    chains = 2
    tune = draws = 200
    client = mlflow.tracking.MlflowClient()

    with mlflow.start_run() as run:
        callback = create_nutpie_log_callback(
            stats=["divergences"],
            run_id=run.info.run_id,
            min_interval=0.0,
        )
        with model:
            compiled = nutpie.compile_pymc_model(model)
            idata = nutpie.sample(
                compiled,
                draws=draws,
                tune=tune,
                chains=chains,
                progress_bar=False,
                progress_callback=callback,
                progress_rate=1,
            )

    logged_totals = {}
    for chain_id in range(chains):
        history = client.get_metric_history(
            run.info.run_id, f"chain_{chain_id}/divergences"
        )
        values = [point.value for point in history]
        steps = [point.step for point in history]

        assert values, f"chain {chain_id} logged nothing"
        # Cumulative counters only ever go up, and steps never go back.
        assert values == sorted(values)
        assert steps == sorted(steps)
        logged_totals[chain_id] = values[-1]

    # nutpie's progress counter excludes warmup divergences, and nutpie keeps warmup in
    # `warmup_sample_stats`, so `sample_stats` holds exactly the draws it counts.
    # The final poll is always logged, so each chain's total matches exactly.
    trace_totals = idata.sample_stats["diverging"].sum("draw").values.tolist()
    assert [logged_totals[chain_id] for chain_id in range(chains)] == trace_totals


def test_nutpie_callback_default_min_interval_reaches_the_end() -> None:
    """With the default `min_interval`, the last step is tune + draws.

    The final poll bypasses the throttle, so the run's end state is logged
    even when no intermediate poll is.
    """
    nutpie = pytest.importorskip("nutpie")

    model = pm.Model()
    with model:
        pm.Normal("x", 0, 1)

    chains = 2
    tune, draws = 200, 200
    client = mlflow.tracking.MlflowClient()

    with mlflow.start_run() as run:
        callback = create_nutpie_log_callback(
            stats=["divergences"],
            run_id=run.info.run_id,
        )
        with model:
            compiled = nutpie.compile_pymc_model(model)
            nutpie.sample(
                compiled,
                draws=draws,
                tune=tune,
                chains=chains,
                progress_bar=False,
                progress_callback=callback,
            )

    for chain_id in range(chains):
        history = client.get_metric_history(
            run.info.run_id, f"chain_{chain_id}/divergences"
        )
        assert history, f"chain {chain_id} logged nothing"
        assert max(point.step for point in history) == tune + draws


def test_nutpie_callback_min_interval_starts_at_the_first_write(mocker) -> None:
    """A poll that only sees warmup must not spend the whole interval.

    Otherwise a long warmup swallows the budget and a run shorter than
    `min_interval` logs nothing at all.
    """
    client = mocker.patch.object(mlflow.tracking, "MlflowClient")
    callback = create_nutpie_log_callback(
        stats=["divergences"], run_id="r", min_interval=60000.0
    )

    callback([_Chain(tuning=True)])
    callback([_Chain(tuning=True, divergences=0)])
    callback([_Chain(finished_draws=1200)])

    assert client.return_value.log_batch.call_count == 1
