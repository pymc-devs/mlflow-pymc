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
"""Live tracking of sampler progress in MLflow.

Metrics can be written while the sampler runs rather than only afterwards.

- :func:`create_log_callback` is passed to ``pm.sample(callback=...)`` and is
  invoked once per draw, for the "pymc" sampler only. It can log parameter
  values as well as stats. Every metric is a write to the tracking store, so
  ``take_every`` (default 100 draws) is what bounds the cost.

- :func:`create_nutpie_log_callback` is passed to
  ``nutpie.sample(progress_callback=...)``. nutpie reports progress
  periodically, per chain, from a background thread of its own, so it logs
  stats only (no parameter values) and at a coarser resolution. The
  callback slot already exists for nutpie's progress bar, so sampling
  throughput is unaffected, though a slow callback can delay the return of
  ``nutpie.sample``, which waits for the in-flight and final callbacks.
  ``pm.sample`` cannot forward it. See
  https://github.com/pymc-devs/pymc/issues/8292.

Both log the cumulative ``divergences`` counter rather than the per-draw
``diverging`` indicator, which makes bursts visible at ``take_every=100``.
"""

import logging
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

import mlflow
from mlflow.entities import Metric

logger = logging.getLogger(__name__)


def _exclude_tuning(func):
    def callback(trace, draw):
        if draw.tuning:
            return

        return func(trace, draw)

    return callback


def _recorded_point(trace, draw) -> Mapping[str, Any]:
    """Return the values PyMC recorded for ``draw``.

    PyMC records each draw in ``trace`` before calling the callback, and the
    default ``NDArray`` trace stores the free variables on their constrained
    scale (``sigma``), next to the sampler's value variables (``sigma_log__``)
    and the deterministics. ``draw.point`` holds only the value variables.

    Traces that do not expose recorded draws, such as ``ZarrChain``, raise
    ``NotImplementedError``; those fall back to ``draw.point``, so no zarr
    read happens here.
    """
    try:
        return trace.point(len(trace) - 1)
    except NotImplementedError:
        return draw.point


def create_log_callback(
    stats: list[str] | None = None,
    parameters: list[str] | None = None,
    exclude_tuning: bool = True,
    take_every: int = 100,
    rebase_steps: bool = False,
) -> Callable[[Any, Any], None]:
    """Create a callback to log sample stats and parameter values to MLflow
    during sampling.

    This callback only works for the "pymc" sampler.

    Parameters
    ----------
    stats : list of str, optional
        List of sample statistics to log from the Draw. Prefer the
        cumulative ``divergences`` over the per-draw ``diverging`` indicator:
        a counter makes divergence bursts visible as changes in slope,
        whereas a ``0/1`` that is only sampled every ``take_every`` draws
        usually misses the rare events it exists to catch.
    parameters : list of str, optional
        Names of variables to log from the draw PyMC has just recorded. A
        model-level name such as ``sigma`` is logged on its constrained scale,
        a value variable name such as ``sigma_log__`` on the sampler's
        unconstrained scale. Deterministics can be logged too. Each value must
        be a scalar, since ``mlflow.log_metrics`` only accepts scalars.
    exclude_tuning : bool, optional
        Whether to exclude tuning steps from logging. Defaults to True.
    take_every : int, optional
        Specifies the interval at which to log values, counted on the logged
        step. Defaults to 100. Each logged metric is a write to the tracking
        store, so the number of writes is bounded by the interval rather
        than by the number of draws. With ``rebase_steps=True`` the grid
        sits on the rebased axis, so step 0 is logged first.
    rebase_steps : bool, optional
        Log post-tuning draws starting at step 0 instead of at their position
        in the full ``tune + draws`` sequence. Defaults to False, which keeps
        the raw ``draw_idx`` axis. Requires ``exclude_tuning=True``.

    Notes
    -----
    In pymc 6, the default ``nuts_sampler`` is nutpie, and pymc only selects
    it when no callback is given, so passing this callback switches sampling
    to the "pymc" sampler. Keep nutpie either by passing
    ``nuts_sampler="nutpie"`` explicitly, or better, log the same numbers
    live with :func:`create_nutpie_log_callback` through ``nutpie.sample``.

    Returns
    -------
    callback : Callable
        The callback function to log sample stats and parameter values to
        MLflow during sampling

    Examples
    --------
    Create example model:

    .. code-block:: python

        import pymc as pm

        with pm.Model() as model:
            mu = pm.Normal("mu")
            sigma = pm.HalfNormal("sigma")
            obs = pm.Normal("obs", mu=mu, sigma=sigma, observed=[1, 2, 3])

    Log off divergences and logp every 100th draw:

    .. code-block:: python

        import mlflow

        from mlflow_pymc import create_log_callback

        callback = create_log_callback(
            stats=["divergences", "model_logp"],
            take_every=100,
        )

        mlflow.set_experiment("Live Tracking Stats")

        with mlflow.start_run():
            idata = pm.sample(model=model, callback=callback)

    Log the running number of divergences instead of a per-draw ``0/1``.
    PyMC's HMC samplers never count divergences during tuning, so the
    counter is zero throughout warmup whatever ``exclude_tuning`` is:

    .. code-block:: python

        from mlflow_pymc import create_log_callback

        callback = create_log_callback(
            stats=["divergences"],
            take_every=100,
        )

    Log the parameters `mu` and `sigma` every 100th draw. PyMC samples
    `sigma` on the unconstrained scale as `sigma_log__`; the callback logs
    `sigma` itself, read from the draw PyMC just recorded. Pass
    `sigma_log__` to log the unconstrained value instead:

    .. code-block:: python

        import mlflow

        from mlflow_pymc import create_log_callback

        callback = create_log_callback(
            parameters=["mu", "sigma"],
            take_every=100,
        )

        mlflow.set_experiment("Live Tracking Parameters")

        with mlflow.start_run():
            idata = pm.sample(model=model, callback=callback)

    """
    if not stats and not parameters:
        raise ValueError("At least one of `stats` or `parameters` must be provided.")

    if rebase_steps and not exclude_tuning:
        raise ValueError("`rebase_steps=True` requires `exclude_tuning=True`.")

    offsets: dict[int, int] = {}

    def _step(chain: int, draw_idx: int) -> int:
        if not rebase_steps:
            return draw_idx

        # First draw of a chain after tuning is where its axis starts.
        return draw_idx - offsets.setdefault(chain, draw_idx)

    def callback(trace, draw):
        chain, draw_idx = draw.chain, draw.draw_idx
        prefix = f"chain_{chain}"
        step = _step(chain, draw_idx)
        # The interval sits on the logged step, so with rebasing the grid is
        # 0, 100, 200 ... and step 0 itself is logged.
        if take_every and step % take_every != 0:
            return

        metrics = {
            f"{prefix}/{stat}": value
            for stat, value in ((s, draw.stats[0][s]) for s in stats or [])
        }

        if not parameters:
            if metrics:
                mlflow.log_metrics(metrics, step=step)
            return

        point = _recorded_point(trace, draw)
        for parameter in parameters:
            if parameter not in point:
                raise KeyError(
                    f"Parameter {parameter!r} not found in the recorded draw. "
                    f"Available keys: {sorted(point)}."
                )
            # `mlflow.log_metrics` is scalar-only. Vector-valued parameters
            # (Dirichlet, Ordered, ZeroSumNormal, ...) raise `MlflowException`
            # here. Expanding them into per-component metrics is left to a
            # follow-up PR.
            metrics[f"{prefix}/{parameter}"] = point[parameter]

        mlflow.log_metrics(metrics, step=step)

    if exclude_tuning:
        callback = _exclude_tuning(callback)

    return callback


# ChainProgress exposes aggregate progress only, and the names differ from
# pymc's sample_stats. `divergences` is the one to chart: like pymc's
# `divergences` it is a running total (over recorded draws only; warmup is
# not counted), so divergence bursts show up as a change in slope instead
# of a spike that `take_every` may miss. `divergences_new` is not a
# ChainProgress field; the callback derives it as a delta since the last
# poll.
NUTPIE_CHAIN_STATS: Mapping[str, Callable[[Any], float]] = {
    "divergences": lambda chain: chain.divergences,
    "step_size": lambda chain: chain.step_size,
    "num_steps": lambda chain: chain.latest_num_steps,
    "total_num_steps": lambda chain: chain.total_num_steps,
    "progress_fraction": lambda chain: chain.finished_draws / chain.total_draws,
    "runtime_seconds": lambda chain: chain.runtime_ms / 1000,
}


def create_nutpie_log_callback(
    stats: list[str] | None = None,
    exclude_tuning: bool = True,
    take_every: int | None = None,
    min_interval: float = 1000.0,
    run_id: str | None = None,
) -> Callable[[list[Any]], None]:
    """Create a ``progress_callback`` that logs nutpie progress to MLflow.

    Unlike :func:`create_log_callback`, which pymc invokes once per draw,
    nutpie invokes this periodically (every ``progress_rate`` ms) from a
    background thread of its own with the progress of *all* chains. Three
    consequences are handled here:

    - **The run must be addressed explicitly.** MLflow keeps the active run
      in a thread-local, so ``mlflow.log_metric`` called from the sampler
      thread does not reach the run started in the main thread; it starts a
      new run of its own. The run id is therefore captured now, while we
      are still on the calling thread, and metrics are logged through
      ``MlflowClient``.
    - **Writes are batched and throttled.** Each poll becomes a single
      ``log_batch`` call, and ``min_interval`` keeps those to one round per
      interval, which is what makes it safe to leave this on for a long
      run. The last poll of the run, where every chain has finished, is
      always logged, so each chain's end state lands even under a coarse
      ``min_interval``.
    - **State is single-use.** The callback tracks per-chain counters, so
      pass a fresh callback to each ``nutpie.sample`` call; a reused one
      would log negative ``divergences_new`` deltas and stale steps.

    Parameters
    ----------
    stats : list of str, optional
        Chain-level statistics to log, including the entries in
        ``NUTPIE_CHAIN_STATS`` and the derived ``divergences_new`` statistic:

        - ``divergences``: Running divergence count per chain.
        - ``divergences_new``: Divergence count since the previous poll.
        - ``step_size``: Current step size.
        - ``num_steps``: Steps in the latest trajectory.
        - ``total_num_steps``: Running total of steps taken.
        - ``progress_fraction``: ``finished_draws / total_draws``.
        - ``runtime_seconds``: Elapsed sampling time in seconds.

        Defaults to ``["divergences", "step_size"]``. ``divergences_new``
        is also accepted and logs the delta since the previous poll, so a
        burst is visible as a spike rather than only a change in slope.
    exclude_tuning : bool, optional
        Whether to skip chains that are still tuning. Defaults to True.
    take_every : int, optional
        Log a chain's stat at most once per this many draws, mirroring
        :func:`create_log_callback`. This bounds the number of write rounds
        to roughly ``total_draws / take_every`` per chain and stat, rather
        than to the poll rate, which depends on how fast the sampler happens
        to be running. Defaults to None, i.e. ``min_interval`` alone bounds
        the writes. ``divergences_new`` ignores this, so a burst is never
        throttled away.
    min_interval : float, optional
        Minimum number of milliseconds between rounds of writes. Defaults to
        1000.0 (one second). Matches the units of ``progress_rate`` on
        ``nutpie.sample``.
        Polls that write nothing, such as when every chain is still tuning,
        do not spend it. A failed write round does spend it, so a dead
        tracking server is retried at the poll rate but bounded to once per
        interval.
    run_id : str, optional
        Run to log to. Defaults to the active run in the calling thread.

    Returns
    -------
    callback : Callable
        A function suitable for ``nutpie.sample(progress_callback=...)``.

    Notes
    -----
    ``pm.sample`` cannot be used to pass this through: it sets
    ``progress_callback`` itself for the progress bar, and raises if a
    ``callback`` is given with ``nuts_sampler="nutpie"``. Call
    ``nutpie.sample`` directly. See https://github.com/pymc-devs/pymc/issues/8292.

    Logged steps are ``finished_draws`` counts, including tuning draws, so
    they cannot be compared one-to-one with the 0-based ``draw_idx`` steps
    the :func:`create_log_callback` writes under the same metric keys.

    Pass at least one tuning draw: nuts-rs asserts ``early_end < num_tune``
    and panics on ``tune=0``. ``pm.sample`` works around this by raising a
    zero tune to one, but a direct call to ``nutpie.sample`` does not.

    Examples
    --------
    .. code-block:: python

        import mlflow
        import nutpie

        from mlflow_pymc import create_nutpie_log_callback

        compiled = nutpie.compile_pymc_model(model)

        # The callback has to be built inside the run: it captures the run id
        # now, because it will be called from a thread that cannot see it.
        with mlflow.start_run():
            callback = create_nutpie_log_callback(stats=["divergences"])
            idata = nutpie.sample(compiled, progress_callback=callback)

    """
    if stats is None:
        stats = ["divergences", "step_size"]
    elif not stats:
        raise ValueError("At least one stat must be provided.")
    stats = list(stats)

    known_stats = [*sorted(NUTPIE_CHAIN_STATS), "divergences_new"]
    if unknown := sorted(set(stats) - set(known_stats)):
        raise ValueError(f"Unknown stats {unknown}. Available: {known_stats}.")

    resolved_run_id = run_id
    if resolved_run_id is None:
        active_run = mlflow.active_run()
        if active_run is not None:
            resolved_run_id = active_run.info.run_id
    if resolved_run_id is None:
        raise ValueError(
            "No active run found in the calling thread. Pass `run_id` "
            "explicitly, or create the callback inside `mlflow.start_run()`."
        )

    client = mlflow.tracking.MlflowClient()
    lock = threading.Lock()
    # Step of the last write per (chain, stat), for the `take_every` grid.
    logged: dict[tuple[int, str], int] = {}
    # Running divergence count per chain, for the `divergences_new` delta.
    divergences: dict[int, int] = {}
    # None until the first round of writes: monotonic time is time since boot,
    # so a 0.0 start would throttle the first poll away on a machine that has
    # been up for less than `min_interval`.
    last_write: float | None = None
    errored = False

    def callback(chains: list[Any]) -> None:
        nonlocal last_write, errored
        try:
            with lock:
                # The rate check and the writes share one lock. nutpie
                # documents a background thread, and several callbacks may
                # still land at the same instant, so the check-then-act has
                # to be atomic.
                now = time.monotonic()
                finished = all(
                    chain.finished_draws == chain.total_draws for chain in chains
                )
                # The final poll of the run is always logged: without this a
                # coarse `min_interval` would drop each chain's end state.
                # The first poll writes too (`last_write` is None), so a run
                # shorter than `min_interval` still logs once.
                if (
                    last_write is not None
                    and not finished
                    and (now - last_write) * 1000 < min_interval
                ):
                    return

                items: list[tuple[tuple[int, str], float, Any, str]] = []
                pending_divergences: dict[int, int] = {}
                for chain_id, chain in enumerate(chains):
                    if exclude_tuning and chain.tuning:
                        continue
                    # nutpie reports `finished_draws` as a count of draws,
                    # tuning included.
                    step = chain.finished_draws
                    for stat in stats:
                        if stat == "divergences_new":
                            # `divergences` is cumulative, so the delta since
                            # the previous poll is what marks a burst. Chains
                            # are identified by position: nutpie hands out a
                            # fresh object per poll, so `id()` is no use.
                            previous = divergences.get(chain_id, 0)
                            value = float(chain.divergences - previous)
                            if value == 0:
                                # Only the bursts are interesting;
                                # `divergences` already carries the total.
                                continue
                            pending_divergences[chain_id] = chain.divergences
                        else:
                            value = float(NUTPIE_CHAIN_STATS[stat](chain))

                        key = (chain_id, stat)
                        last_step = logged.get(key)
                        if (
                            take_every
                            and stat != "divergences_new"
                            and last_step is not None
                            and chain.finished_draws - last_step < take_every
                        ):
                            continue
                        items.append((key, value, step, f"chain_{chain_id}/{stat}"))

                if not items:
                    # A poll during warmup writes nothing, and counting it
                    # would spend the whole interval before the first real
                    # metric.
                    return

                client.log_batch(
                    resolved_run_id,
                    metrics=[
                        Metric(key, value, int(time.time() * 1000), step)
                        for _, value, step, key in items
                    ],
                )
                # Only commit the state for numbers that reached the store,
                # so a failed write does not eat a `divergences_new` delta.
                for (chain_id, stat), _, step, _ in items:
                    logged[(chain_id, stat)] = step
                divergences.update(pending_divergences)
                last_write = now
        except Exception:
            # nutpie prints callback exceptions and carries on, so without
            # this a broken callback would look like a silent no-op. A
            # failed round spends the interval, and only the first failure
            # logs a full traceback.
            last_write = now
            if errored:
                logger.debug("Failed to log nutpie progress to MLflow.")
            else:
                logger.exception("Failed to log nutpie progress to MLflow.")
                errored = True

    return callback
