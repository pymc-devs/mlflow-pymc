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
"""Tests for ``mlflow_pymc.autolog``.

Real sampling runs are kept to short chains, and the wiring tests swap
``pm.sample`` for ``pymc.testing.mock_sample`` so a logging mistake surfaces in
seconds instead of after a sampling run. Mock output is identical prior draws
per chain: it is only ever asserted on for the logging wiring, never for
convergence or model behavior.
"""

import functools
import sys
from collections import namedtuple
from collections.abc import Iterator
from functools import partial

import mlflow
import numpy as np
import pymc as pm
import pymc.testing
import pytest
import xarray as xr
from mlflow.client import MlflowClient
from pymc.exceptions import SamplingError

import mlflow_pymc
from mlflow_pymc import autolog, log_error
from mlflow_pymc.autolog import _without_autolog_wrappers

seed = sum(map(ord, "mlflow-with-pymc"))
rng = np.random.default_rng(seed)

RunData = namedtuple(
    "RunData",
    ["inputs", "params", "metrics", "tags", "artifacts"],
)


def get_run_data(run_id) -> RunData:
    # Adapted from mlflow tests for sklearn autolog
    client = MlflowClient()
    run = client.get_run(run_id)
    data = run.data
    # Ignore tags mlflow logs by default (e.g. "mlflow.user")
    tags = {k: v for k, v in data.tags.items() if not k.startswith("mlflow.")}
    artifacts = [f.path for f in client.list_artifacts(run_id)]
    inputs = [inp for inp in run.inputs.dataset_inputs]

    return RunData(
        inputs=inputs,
        params=data.params,
        metrics=data.metrics,
        tags=tags,
        artifacts=artifacts,
    )


def _wrapper_depth(func) -> int:
    depth = 0
    while hasattr(func, "__wrapped__"):
        func = func.__wrapped__
        depth += 1
    return depth


@pytest.fixture(scope="module")
def bad_starting_point_model() -> pm.Model:
    data = [-5, -3, -1, 0, 1]

    coords = {"idx": range(len(data))}
    with pm.Model(coords=coords) as model:
        alpha = pm.HalfNormal("alpha")
        beta = pm.HalfNormal("beta")

        pm.Gamma("obs", alpha=alpha, beta=beta, observed=data, dims="idx")

    return model


@pytest.fixture(autouse=True)
def autolog_patched() -> Iterator[None]:
    """Enable autologging for each test and restore the patched callables.

    The originals are saved and restored unconditionally: tests may swap
    ``pm.sample`` for the mock sampler, and a test that leaves a foreign
    wrapper behind must not leak into the next test.
    """
    original = (pm.sample, pm.find_MAP)

    autolog()

    yield

    pm.sample, pm.find_MAP = original


def mock_sample(**sample_stats_creators) -> partial:
    """A ``pm.sample`` replacement wired for the wiring tests.

    The mocked result has no ``sample_stats`` group by default, and diagnostic
    logging needs one, so ``diverging`` is created as all zeros.
    """
    return partial(
        pymc.testing.mock_sample,
        sample_stats={
            "diverging": lambda size: np.zeros(size),
            **sample_stats_creators,
        },
    )


@pytest.mark.parametrize("nuts_sampler", ["pymc", "nutpie"])
def test_autolog_pymc_model(model_with_likelihood, nuts_sampler) -> None:
    mlflow.set_experiment("mlflow-pymc-test-suite-pymc-model")
    with mlflow.start_run() as run:
        draws = 30
        tune = 25
        chains = 2
        pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            model=model_with_likelihood,
            nuts_sampler=nuts_sampler,
        )

    assert mlflow.active_run() is None

    run_id = run.info.run_id
    inputs, params, metrics, tags, artifacts = get_run_data(run_id)

    assert params["draws"] == str(draws)
    assert params["chains"] == str(chains)
    assert params["posterior_samples"] == str(draws * chains)
    assert params["tuning_steps"] == str(tune)
    assert params["tuning_samples"] == str(tune * chains)
    assert params["inference_library"] == nuts_sampler
    assert params["inference_library_version"]
    assert params["n_free_RVs"] == "2"
    assert params["n_observed_RVs"] == "1"
    assert params["n_deterministics"] == "0"
    assert params["n_potentials"] == "0"
    assert params["likelihood"] == "Normal"
    # The requested sampler is what ran, so only the effective one is logged.
    assert "requested_nuts_sampler" not in params
    assert params["nuts_sampler"] == nuts_sampler

    assert metrics["total_divergences"] >= 0.0
    # nutpie reports sampling time; so does the built-in sampler on pymc 6.
    assert metrics["sampling_time"] >= 0.0
    assert metrics["time_per_draw"] >= 0.0

    assert tags == {"inference_type": "mcmc"}

    assert artifacts == [
        "coords.json",
        "idata.nc",
        "model_graph.pdf",
        "model_repr.txt",
        "summary.html",
    ]

    assert len(inputs) == 1


def test_autolog_stamps_run_id_on_the_idata(model_with_likelihood) -> None:
    mlflow.set_experiment("mlflow-pymc-test-suite-run-id")
    with mlflow.start_run() as run:
        idata = pm.sample(
            draws=10,
            tune=5,
            chains=1,
            model=model_with_likelihood,
            nuts_sampler="pymc",
        )

    assert idata.attrs["mlflow_run_id"] == run.info.run_id


def test_autolog_without_an_active_run_starts_one_implicitly(
    model_with_likelihood,
) -> None:
    """With no active run, mlflow's fluent logging starts one implicitly.

    The same thing happens with mlflow's other autolog flavors, so sampling
    outside ``mlflow.start_run()`` still leaves a complete run behind, only
    one the caller did not open.
    """
    mlflow.set_experiment("mlflow-pymc-test-suite-no-active-run")
    assert mlflow.active_run() is None
    try:
        idata = pm.sample(
            draws=10,
            tune=5,
            chains=1,
            model=model_with_likelihood,
            nuts_sampler="pymc",
        )

        run_id = idata.attrs["mlflow_run_id"]
        artifacts = [f.path for f in MlflowClient().list_artifacts(run_id)]
        assert "idata.nc" in artifacts
    finally:
        mlflow.end_run()


@pytest.mark.parametrize("nuts_sampler", ["pymc", "nutpie"])
def test_sample_error_logged(bad_starting_point_model, nuts_sampler: str) -> None:
    mlflow.set_experiment("mlflow-pymc-test-suite-error-model")
    with mlflow.start_run() as run:
        draws = 30
        tune = 25
        chains = 2
        try:
            pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                model=bad_starting_point_model,
                nuts_sampler=nuts_sampler,
            )
        except Exception as e:
            error = RuntimeError if nuts_sampler == "nutpie" else SamplingError
            assert isinstance(e, error)

    assert mlflow.active_run() is None

    run_id = run.info.run_id
    *_, artifacts = get_run_data(run_id)

    assert "sample-error.txt" in artifacts


def test_find_MAP_logs_model_info(model_with_likelihood) -> None:
    mlflow.set_experiment("mlflow-pymc-test-suite-find-map")
    with mlflow.start_run() as run:
        pm.find_MAP(model=model_with_likelihood)

    _, params, _, tags, artifacts = get_run_data(run.info.run_id)

    assert params["n_free_RVs"] == "2"
    assert params["n_observed_RVs"] == "1"
    assert params["n_deterministics"] == "0"
    assert params["n_potentials"] == "0"
    assert params["likelihood"] == "Normal"

    # The idata, diagnostics and summary belong to sampling, not to find_MAP.
    assert tags == {}
    assert artifacts == ["coords.json", "model_graph.pdf", "model_repr.txt"]


def test_autolog_mock_sample_logs_end_to_end(model_with_likelihood) -> None:
    """Cheap wiring test: the whole pipeline runs on prior-predictive draws.

    The mock runs the prior-predictive sampler, whose result carries
    ``inference_library="pymc"``; requesting nutpie anyway exercises the
    requested-versus-effective mismatch logging.
    """
    mock = mock_sample()
    pm.sample = mock
    autolog()  # wraps the mock
    mlflow.set_experiment("mlflow-pymc-test-suite-mock")

    with mlflow.start_run() as run:
        idata = pm.sample(
            draws=10,
            tune=5,
            chains=2,
            model=model_with_likelihood,
            nuts_sampler="nutpie",
        )

    _, params, metrics, tags, artifacts = get_run_data(run.info.run_id)

    assert params["draws"] == "10"
    assert params["chains"] == "2"
    assert params["posterior_samples"] == "20"
    assert params["tuning_steps"] == "5"
    assert params["tuning_samples"] == "10"
    # The mock runs the prior-predictive sampler, so the effective one is "pymc".
    assert params["nuts_sampler"] == "pymc"
    # Requested "nutpie", effective "pymc": the mismatch is recorded.
    assert params["requested_nuts_sampler"] == "nutpie"

    assert metrics["total_divergences"] == 0.0
    assert "sampling_time" not in metrics

    assert tags == {"inference_type": "mcmc"}

    assert artifacts == [
        "coords.json",
        "idata.nc",
        "model_graph.pdf",
        "model_repr.txt",
        "summary.html",
    ]

    assert idata.attrs["mlflow_run_id"] == run.info.run_id
    # The mock gives identical chains; check the wiring, never the fit.
    posterior = idata["posterior"]
    assert dict(posterior.sizes) == {"chain": 2, "draw": 10}


def test_autolog_mock_sample_idata_loads_back(model_with_likelihood, tmp_path) -> None:
    """The logged ``idata.nc`` artifact is a tree a later session can open."""
    pm.sample = mock_sample()
    autolog()
    mlflow.set_experiment("mlflow-pymc-test-suite-mock-idata")

    with mlflow.start_run() as run:
        idata = pm.sample(draws=5, chains=1, model=model_with_likelihood)

    artifact_uri = f"{run.info.artifact_uri}/idata.nc"
    loaded = mlflow_pymc.load_idata(mlflow.artifacts.download_artifacts(artifact_uri))

    assert idata.attrs["mlflow_run_id"] == run.info.run_id
    xr.testing.assert_equal(
        loaded["posterior"].to_dataset(), idata["posterior"].to_dataset()
    )


def test_autolog_returns_non_datatree_result_unchanged(
    model_with_likelihood, capsys
) -> None:
    """MultiTrace results (``return_inferencedata=False``) log nothing DataTree-y."""

    class MultiTraceStub:
        pass

    trace = MultiTraceStub()

    def stub_sample(*args, **kwargs):
        return trace

    pm.sample = stub_sample
    autolog()  # wraps the stub
    mlflow.set_experiment("mlflow-pymc-test-suite-multi-trace")

    with mlflow.start_run() as run:
        result = pm.sample(model=model_with_likelihood)

    assert result is trace

    _, params, _, tags, artifacts = get_run_data(run.info.run_id)

    # Model-level logging still happens.
    assert params["n_free_RVs"] == "2"
    assert params["pymc_version"] == pm.__version__
    assert tags == {"inference_type": "mcmc"}
    # Nothing that only makes sense for a DataTree: no run stamp, no effective
    # sampler, no diagnostics, summary, or inference-data artifact.
    assert "nuts_sampler" not in params
    assert artifacts == ["coords.json", "model_graph.pdf", "model_repr.txt"]


def test_autolog_rejects_unknown_idata_format() -> None:
    before = (pm.sample, pm.find_MAP)

    with pytest.raises(ValueError, match="idata_format"):
        autolog(idata_format="parquet")

    assert (pm.sample, pm.find_MAP) == before


def test_autolog_zarr_requires_zarr(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "zarr", None)
    with pytest.raises(ImportError, match=r"mlflow-pymc\[zarr\]"):
        autolog(idata_format="zarr")


def test_autolog_zarr_requires_a_writing_xarray(monkeypatch) -> None:
    monkeypatch.setattr(xr, "__version__", "2025.4.0")
    with pytest.raises(ImportError, match=r"xarray>=2025\.6\.0"):
        autolog(idata_format="zarr")


def test_autolog_disable_skips_the_zarr_preflight(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "zarr", None)
    autolog(idata_format="zarr", disable=True)


@pytest.mark.parametrize(
    ("bad_call", "error"),
    [
        ({"idata_format": "bogus"}, ValueError),
        ({"idata_format": "zarr"}, ImportError),
    ],
    ids=["unknown-format", "old-xarray"],
)
def test_rejected_autolog_call_keeps_autologging_disabled(
    model_with_likelihood, monkeypatch, bad_call, error
) -> None:
    autolog(disable=True)

    # Only the rejected call sees the old xarray.
    with monkeypatch.context() as patch:
        patch.setattr(xr, "__version__", "2025.4.0")
        with pytest.raises(error):
            autolog(**bad_call)

    mlflow.set_experiment("mlflow-pymc-test-suite-rejected-call")
    with mlflow.start_run() as run:
        pm.find_MAP(model=model_with_likelihood)

    _, params, _, _, artifacts = get_run_data(run.info.run_id)
    assert artifacts == []
    assert params == {}


def test_autolog_does_not_stack_wrappers() -> None:
    patched = [pm.sample, pm.find_MAP]
    depths = [_wrapper_depth(f) for f in patched]

    autolog()
    autolog()

    assert [_wrapper_depth(f) for f in patched] == depths


def test_autolog_keeps_wrappers_it_did_not_install() -> None:
    original = _without_autolog_wrappers(pm.find_MAP)

    @functools.wraps(original)
    def foreign(*args, **kwargs):
        return original(*args, **kwargs)

    pm.find_MAP = foreign
    try:
        autolog()

        assert pm.find_MAP.__wrapped__ is foreign
        assert _without_autolog_wrappers(pm.find_MAP) is foreign
    finally:
        pm.find_MAP = original


def test_autolog_disable_switches_the_patches_off(model_with_likelihood) -> None:
    autolog(disable=True)

    mlflow.set_experiment("mlflow-pymc-test-suite-disabled")
    with mlflow.start_run() as run:
        pm.find_MAP(model=model_with_likelihood)

    _, params, _, tags, artifacts = get_run_data(run.info.run_id)
    assert artifacts == []
    assert params == {}
    assert tags == {}


def test_autolog_disable_passes_straight_through(monkeypatch) -> None:
    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return "result"

    monkeypatch.setattr(pm, "find_MAP", original)
    autolog()  # wraps `original`
    autolog(disable=True)

    mlflow.set_experiment("mlflow-pymc-test-suite-straight-through")
    with mlflow.start_run() as run:
        assert pm.find_MAP(object()) == "result"

    assert len(calls) == 1
    _, params, _, _, artifacts = get_run_data(run.info.run_id)
    assert params == {}
    assert artifacts == []


def test_autolog_disable_skips_error_logging(bad_starting_point_model) -> None:
    autolog(disable=True)

    mlflow.set_experiment("mlflow-pymc-test-suite-disabled-error")
    with mlflow.start_run() as run, pytest.raises(SamplingError):
        pm.sample(
            draws=5,
            tune=5,
            chains=1,
            model=bad_starting_point_model,
            nuts_sampler="pymc",
        )

    assert get_run_data(run.info.run_id).artifacts == []


def test_log_error() -> None:
    mlflow.set_experiment("mlflow-pymc-test-suite-log-error")

    class MyException(Exception):
        """Custom exception for testing purposes."""

    def foo():
        raise MyException("This is an error")

    def bar():
        foo()

    def baz():
        bar()

    file_name = "sample-error.txt"
    main = log_error(baz, file_name=file_name)

    with mlflow.start_run() as run:
        with pytest.raises(MyException, match=r"This is an error"):
            main()

    assert mlflow.active_run() is None

    run_data = get_run_data(run.info.run_id)

    assert run_data.artifacts == [file_name]

    artifact_uri = f"{run.info.artifact_uri}/{file_name}"
    loaded_artifact = mlflow.artifacts.load_text(artifact_uri)

    lines = [
        "in baz",
        "in bar",
        "in foo",
        "This is an error",
    ]
    for line in lines:
        assert line in loaded_artifact
