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
convergence or model behavior. The predictive wiring tests swap
``pm.sample_prior_predictive`` and ``pm.sample_posterior_predictive`` for stubs
returning a canned ``DataTree``, so they never sample at all.
"""

import functools
import sys
import types
from collections import namedtuple
from collections.abc import Callable, Iterator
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
from mlflow_pymc import (
    autolog,
    log_approximate_diagnostics,
    log_error,
    log_optimizer_result,
)
from mlflow_pymc.autolog import (
    _predictive_artifact_name,
    _without_autolog_wrappers,
)
from mlflow_pymc.idata import IdataFormat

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
    original = (
        pm.sample,
        pm.fit,
        pm.find_MAP,
        pm.sample_prior_predictive,
        pm.sample_posterior_predictive,
    )

    autolog()

    yield

    pm.sample, pm.fit, pm.find_MAP = original[:3]
    pm.sample_prior_predictive, pm.sample_posterior_predictive = original[3:]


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

    # The mock sampler runs pm.sample_prior_predictive under the hood, so the
    # predictive patch logs its artifact as well; real pm.sample does not.
    assert artifacts == [
        "coords.json",
        "idata.nc",
        "model_graph.pdf",
        "model_repr.txt",
        "prior_predictive.nc",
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


def predictive_stub(groups: dict[str, xr.Dataset]) -> Callable:
    """A ``pm.sample_*_predictive`` replacement returning a canned result."""
    result = xr.DataTree.from_dict(groups)

    def stub(*args, **kwargs):
        return result

    return stub


def predictive_dataset(name: str = "x") -> xr.Dataset:
    """A one-variable dataset for a group of a canned predictive result."""
    return xr.Dataset({name: (("chain", "draw"), np.zeros((1, 3)))})


def assert_predictive_artifact(run, artifact: str, expected_groups: set[str]):
    """The logged artifact holds only ``expected_groups`` and the run id stamp."""
    assert get_run_data(run.info.run_id).artifacts == [artifact]

    artifact_uri = f"{run.info.artifact_uri}/{artifact}"
    loaded = mlflow_pymc.load_idata(mlflow.artifacts.download_artifacts(artifact_uri))

    assert set(loaded.children) == expected_groups
    assert loaded.attrs["mlflow_run_id"] == run.info.run_id


def test_predictive_artifact_names_follow_idata_format() -> None:
    assert (
        _predictive_artifact_name("prior_predictive", IdataFormat.NETCDF)
        == "prior_predictive.nc"
    )
    assert (
        _predictive_artifact_name("posterior_predictive", IdataFormat.ZARR)
        == "posterior_predictive.zarr"
    )


@pytest.mark.parametrize("idata_format", ["netcdf", "zarr"])
def test_autolog_prior_predictive_logs_only_prior_groups(idata_format) -> None:
    """The artifact keeps the prior groups; other groups are not logged."""
    pm.sample_prior_predictive = predictive_stub(
        {
            "prior": predictive_dataset("mu"),
            "prior_predictive": predictive_dataset("obs"),
            "observed_data": predictive_dataset("observed"),
        }
    )
    autolog(idata_format=idata_format)  # wraps the stub
    mlflow.set_experiment("mlflow-pymc-test-suite-prior-predictive")

    with mlflow.start_run() as run:
        result = pm.sample_prior_predictive(model=None)

    fmt = IdataFormat(idata_format)
    assert_predictive_artifact(
        run,
        f"prior_predictive{fmt.suffix}",
        expected_groups={"prior", "prior_predictive"},
    )
    # The returned result carries the stamp too, like the main trace.
    assert result.attrs["mlflow_run_id"] == run.info.run_id


@pytest.mark.parametrize("idata_format", ["netcdf", "zarr"])
def test_autolog_posterior_predictive_logs_only_the_predictive_group(
    idata_format,
) -> None:
    """The artifact keeps ``posterior_predictive``; the posterior is not in it."""
    pm.sample_posterior_predictive = predictive_stub(
        {
            "posterior": predictive_dataset("mu"),
            "posterior_predictive": predictive_dataset("obs"),
        }
    )
    autolog(idata_format=idata_format)  # wraps the stub
    mlflow.set_experiment("mlflow-pymc-test-suite-posterior-predictive")

    with mlflow.start_run() as run:
        pm.sample_posterior_predictive()

    fmt = IdataFormat(idata_format)
    assert_predictive_artifact(
        run,
        f"posterior_predictive{fmt.suffix}",
        expected_groups={"posterior_predictive"},
    )


@pytest.mark.parametrize("idata_format", ["netcdf", "zarr"])
def test_autolog_posterior_predictive_predictions_true_gets_its_own_artifact(
    idata_format,
) -> None:
    """Out-of-sample ``predictions=True`` draws land in a ``predictions`` artifact."""
    pm.sample_posterior_predictive = predictive_stub(
        {"predictions": predictive_dataset("obs")}
    )
    autolog(idata_format=idata_format)  # wraps the stub
    mlflow.set_experiment("mlflow-pymc-test-suite-predictions-artifact")

    with mlflow.start_run() as run:
        result = pm.sample_posterior_predictive(predictions=True)

    fmt = IdataFormat(idata_format)
    assert_predictive_artifact(
        run,
        f"predictions{fmt.suffix}",
        expected_groups={"predictions"},
    )
    assert result.attrs["mlflow_run_id"] == run.info.run_id


def test_autolog_predictive_without_an_active_run_stamps_the_implicit_run() -> None:
    """With no active run, the artifact and its stamp land in the same run."""
    pm.sample_prior_predictive = predictive_stub(
        {"prior": predictive_dataset("mu"), "prior_predictive": predictive_dataset()}
    )
    autolog()  # wraps the stub
    mlflow.set_experiment("mlflow-pymc-test-suite-predictive-no-run")

    try:
        assert mlflow.active_run() is None
        result = pm.sample_prior_predictive()

        # The predictive call started a run implicitly and logged into it.
        run = mlflow.active_run()
        assert run is not None
        assert_predictive_artifact(
            run,
            "prior_predictive.nc",
            expected_groups={"prior", "prior_predictive"},
        )
        assert result.attrs["mlflow_run_id"] == run.info.run_id
    finally:
        mlflow.end_run()


def test_autolog_predictive_ignores_non_datatree_results() -> None:
    """A result that is not a ``DataTree`` is returned without logging."""

    def stub(*args, **kwargs):
        return {"obs": np.zeros((1, 3))}

    pm.sample_prior_predictive = stub
    autolog()  # wraps the stub
    mlflow.set_experiment("mlflow-pymc-test-suite-predictive-dict")

    with mlflow.start_run() as run:
        result = pm.sample_prior_predictive()

    assert list(result) == ["obs"]
    assert result["obs"].tolist() == [[0.0, 0.0, 0.0]]
    assert get_run_data(run.info.run_id).artifacts == []


def test_autolog_disable_skips_predictive_logging() -> None:
    calls = []

    def stub(*args, **kwargs):
        calls.append(kwargs)
        return xr.DataTree.from_dict({"prior_predictive": predictive_dataset()})

    pm.sample_prior_predictive = stub
    autolog()  # wraps the stub
    autolog(disable=True)
    mlflow.set_experiment("mlflow-pymc-test-suite-predictive-disabled")

    with mlflow.start_run() as run:
        pm.sample_prior_predictive()

    assert len(calls) == 1
    assert get_run_data(run.info.run_id).artifacts == []


class FakeApprox:
    """A ``pm.fit`` result with an ELBO history and a canned posterior.

    Mirrors the ``Approximation`` surface the variational logging reads:
    ``hist`` (the loss), ``ndim``, ``params`` and ``sample(draws=...)``.
    No real fitting happens and the draws are never asserted on.
    """

    def __init__(self, hist: list[float]) -> None:
        self.hist = np.asarray(hist)
        self.ndim = 4
        self.params = [object(), object()]
        self.sample_calls: list[int] = []

    def sample(self, draws: int) -> xr.DataTree:
        self.sample_calls.append(draws)
        return xr.DataTree.from_dict(
            {
                "posterior": predictive_dataset("mu"),
                "observed_data": predictive_dataset("observed"),
            }
        )


def fit_stub(approx: FakeApprox) -> Callable:
    """A ``pm.fit`` replacement returning the given approximation.

    The signature mirrors ``pm.fit`` so the wrapper's positional binding
    (``fit`` accepts its keyword arguments positionally) has something
    to bind against.
    """

    def stub(n=10000, method="advi", model=None, **kwargs):
        return approx

    return stub


def test_autolog_variational_fit(model_with_likelihood) -> None:
    """A ``pm.fit`` run logs the ELBO history and a sampled posterior.

    The approximation is a stub; the fit never happens. The ELBO check
    exercises the sign flip: the stub ``hist`` holds the loss, so the
    logged metric is its negation.
    """
    approx = FakeApprox(hist=[3.0, 1.0, 2.0])
    pm.fit = fit_stub(approx)
    autolog()  # wraps the stub
    mlflow.set_experiment("mlflow-pymc-test-suite-variational")

    with mlflow.start_run() as run:
        returned = pm.fit(n=3, model=model_with_likelihood)

    assert returned is approx

    _, params, _, tags, artifacts = get_run_data(run.info.run_id)

    assert tags == {"inference_type": "variational"}
    assert params["approximation_class"] == "FakeApprox"
    # The latent dimension count, not the (always two-element) list of
    # PyTensor shared variables behind the approximation.
    assert params["n_free_params"] == "4"
    # hist is the loss (negative ELBO); the sign-flipped history is
    # (-3.0, -1.0, -2.0), so the final value and the max differ.
    assert params["final_elbo"] == "-2.0"
    assert params["max_elbo"] == "-1.0"

    history = MlflowClient().get_metric_history(run.info.run_id, "elbo")
    assert [(metric.step, metric.value) for metric in history] == [
        (0, -3.0),
        (1, -1.0),
        (2, -2.0),
    ]

    # Default vi_draws: the draws come from the fitted approximation.
    assert approx.sample_calls == [500]
    assert artifacts == [
        "coords.json",
        "idata.nc",
        "model_graph.pdf",
        "model_repr.txt",
        "summary.html",
    ]


def test_autolog_variational_fit_positional_model(model_with_likelihood) -> None:
    """A positional ``pm.fit(3, "advi", model)`` call still finds the model."""
    approx = FakeApprox(hist=[1.0])
    pm.fit = fit_stub(approx)
    autolog()
    mlflow.set_experiment("mlflow-pymc-test-suite-variational-positional")

    with mlflow.start_run() as run:
        pm.fit(3, "advi", model_with_likelihood)

    _, params, _, tags, _ = get_run_data(run.info.run_id)

    assert tags == {"inference_type": "variational"}
    assert params["approximation_class"] == "FakeApprox"


def test_autolog_variational_fit_vi_draws_zero(model_with_likelihood) -> None:
    """``vi_draws=0`` skips the posterior pass, not the ELBO history."""
    approx = FakeApprox(hist=[2.0])
    pm.fit = fit_stub(approx)
    autolog(vi_draws=0)  # wraps the stub
    mlflow.set_experiment("mlflow-pymc-test-suite-variational-no-draws")

    with mlflow.start_run() as run:
        pm.fit(n=1, model=model_with_likelihood)

    _, params, metrics, _, artifacts = get_run_data(run.info.run_id)

    assert approx.sample_calls == []
    assert params["final_elbo"] == "-2.0"
    assert params["max_elbo"] == "-2.0"
    assert metrics["elbo"] == -2.0
    assert artifacts == ["coords.json", "model_graph.pdf", "model_repr.txt"]


def test_autolog_rejects_negative_vi_draws() -> None:
    before = (pm.sample, pm.fit, pm.find_MAP)

    with pytest.raises(ValueError, match="vi_draws"):
        autolog(vi_draws=-1)

    assert (pm.sample, pm.fit, pm.find_MAP) == before


def optimizer_result_dataset(**overrides) -> xr.Dataset:
    """A canned ``optimizer_result`` group, as pymc-extras fitters build it."""
    values = {
        "fun": 12.5,
        "nit": 7,
        "nfev": 21,
        "njev": 7,
        "success": True,
        "message": "Optimization terminated successfully.",
        "status": 0,
        "method": "trust-ncg",
        "x": np.array([1.0, 2.0]),
    }
    values.update(overrides)
    return xr.Dataset(
        {
            name: ((), value) if np.ndim(value) == 0 else (("variables",), value)
            for name, value in values.items()
        }
    )


def approximate_idata() -> xr.DataTree:
    """A canned approximate-fitter result: posterior, data, optimizer."""
    return xr.DataTree.from_dict(
        {
            "posterior": predictive_dataset("mu"),
            "observed_data": predictive_dataset("observed"),
            "optimizer_result": optimizer_result_dataset(),
        }
    )


def install_stub_pymc_extras(monkeypatch, **fitters: Callable) -> types.ModuleType:
    """Put a stub ``pymc_extras`` package in ``sys.modules``.

    The stub only carries the fitters given, so the lazy import inside
    ``autolog`` finds them without the real package, which is not a
    dependency of this package.
    """
    package = types.ModuleType("pymc_extras")
    inference = types.ModuleType("pymc_extras.inference")
    for name, stub in fitters.items():
        setattr(inference, name, stub)
        setattr(package, name, stub)
    package.inference = inference
    monkeypatch.setitem(sys.modules, "pymc_extras", package)
    monkeypatch.setitem(sys.modules, "pymc_extras.inference", inference)
    return package


def test_autolog_approximate_fitter(model_with_likelihood, monkeypatch) -> None:
    """An approximate fit logs provenance, optimizer result and the idata."""
    result = approximate_idata()

    def stub(*args, **kwargs):
        return result

    package = install_stub_pymc_extras(monkeypatch, fit_dadvi=stub)
    autolog()  # wraps the stub
    mlflow.set_experiment("mlflow-pymc-test-suite-approximate")

    with mlflow.start_run() as run:
        returned = package.fit_dadvi(model=model_with_likelihood)

    assert returned is result

    _, params, _, tags, artifacts = get_run_data(run.info.run_id)

    assert tags == {"inference_type": "approximate"}
    assert params["fitter"] == "fit_dadvi"
    # Both attribute routes reach the same wrapper.
    assert package.inference.fit_dadvi is package.fit_dadvi

    assert params["posterior_chains"] == "1"
    assert params["posterior_draws"] == "3"
    assert params["posterior_samples"] == "3"

    assert params["optimizer_objective"] == "12.5"
    assert params["optimizer_iterations"] == "7"
    assert params["optimizer_function_evaluations"] == "21"
    assert params["optimizer_success"] == "True"
    assert params["optimizer_message"] == "Optimization terminated successfully."

    assert params["optimizer_gradient_evaluations"] == "7"
    assert params["optimizer_status"] == "0"
    assert params["optimizer_method"] == "trust-ncg"

    assert artifacts == [
        "coords.json",
        "idata.nc",
        "model_graph.pdf",
        "model_repr.txt",
        "summary.html",
    ]
    assert result.attrs["mlflow_run_id"] == run.info.run_id


def test_autolog_approximate_fitter_pathfinder(
    model_with_likelihood, monkeypatch
) -> None:
    """fit_pathfinder logs the same provenance through its stub.

    End-to-end Pathfinder coverage waits on an upstream
    ``functools.partial(callback)`` bug in pymc-extras, so the stub
    stands in for the real fitter.
    """
    result = approximate_idata()

    def stub(*args, **kwargs):
        return result

    package = install_stub_pymc_extras(monkeypatch, fit_pathfinder=stub)
    autolog()  # wraps the stub
    mlflow.set_experiment("mlflow-pymc-test-suite-approximate-pathfinder")

    with mlflow.start_run() as run:
        returned = package.fit_pathfinder(model=model_with_likelihood)

    assert returned is result

    _, params, _, tags, artifacts = get_run_data(run.info.run_id)

    assert tags == {"inference_type": "approximate"}
    assert params["fitter"] == "fit_pathfinder"
    # Both attribute routes reach the same wrapper.
    assert package.inference.fit_pathfinder is package.fit_pathfinder

    assert params["posterior_chains"] == "1"
    assert params["optimizer_success"] == "True"

    assert artifacts == [
        "coords.json",
        "idata.nc",
        "model_graph.pdf",
        "model_repr.txt",
        "summary.html",
    ]
    assert result.attrs["mlflow_run_id"] == run.info.run_id


def test_autolog_approximate_fitter_accepts_a_positional_model(
    model_with_likelihood, monkeypatch
) -> None:
    """A positional model call reaches the wrapper outside a model context."""
    result = approximate_idata()

    def stub(model=None, **kwargs):
        return result

    package = install_stub_pymc_extras(monkeypatch, fit_dadvi=stub)
    autolog()  # wraps the stub
    mlflow.set_experiment("mlflow-pymc-test-suite-approximate-positional")

    with mlflow.start_run() as run:
        returned = package.fit_dadvi(model_with_likelihood)

    assert returned is result
    assert get_run_data(run.info.run_id).tags == {"inference_type": "approximate"}


def test_autolog_approximate_fitter_wraps_its_defining_submodule(
    model_with_likelihood, monkeypatch
) -> None:
    """pmx.fit imports fit_laplace from the submodule: that route logs too."""
    result = approximate_idata()

    def stub(model=None, **kwargs):
        return result

    # Real fitters are defined in subpackages like
    # ``pymc_extras.inference.laplace_approx``, which ``pmx.fit`` imports
    # them from: fake that route with the stub's ``__module__`` pointed there.
    stub.__module__ = "pymc_extras.inference.laplace_approx"
    submodule = types.ModuleType("pymc_extras.inference.laplace_approx")
    setattr(submodule, "fit_laplace", stub)
    package = install_stub_pymc_extras(monkeypatch, fit_laplace=stub)
    package.inference.laplace_approx = submodule
    monkeypatch.setitem(sys.modules, "pymc_extras.inference.laplace_approx", submodule)

    autolog()  # wraps the stub everywhere it sits
    mlflow.set_experiment("mlflow-pymc-test-suite-approximate-submodule")

    with mlflow.start_run() as run:
        returned = submodule.fit_laplace(model=model_with_likelihood)

    assert returned is result
    assert get_run_data(run.info.run_id).tags == {"inference_type": "approximate"}
    # The submodule route reaches the same wrapper as the package routes.
    assert submodule.fit_laplace is package.inference.fit_laplace


def test_autolog_approximate_fitters_do_not_stack(monkeypatch) -> None:
    def stub(*args, **kwargs):
        return approximate_idata()

    package = install_stub_pymc_extras(monkeypatch, fit_laplace=stub)

    autolog()
    autolog()

    assert _wrapper_depth(package.fit_laplace) == 1


def test_autolog_skips_approximate_fitters_without_pymc_extras(
    model_with_likelihood, monkeypatch
) -> None:
    """Without pymc-extras, autolog silently skips the fitters.

    ``sys.modules["pymc_extras"] = None`` makes ``import pymc_extras``
    raise, like a missing install, and the pymc patches still apply.
    """
    monkeypatch.setitem(sys.modules, "pymc_extras", None)

    autolog()

    mlflow.set_experiment("mlflow-pymc-test-suite-approximate-absent")
    with mlflow.start_run() as run:
        pm.find_MAP(model=model_with_likelihood)

    _, params, _, tags, artifacts = get_run_data(run.info.run_id)
    assert params["n_free_RVs"] == "2"
    assert tags == {}
    assert artifacts == ["coords.json", "model_graph.pdf", "model_repr.txt"]


def test_log_optimizer_result_partial_fields() -> None:
    """Fields the optimizer did not report are not logged."""
    idata = xr.DataTree.from_dict(
        {
            "posterior": predictive_dataset(),
            "optimizer_result": optimizer_result_dataset(
                nit=None, nfev=None, njev=None, status=None, method=None
            ),
        }
    )
    mlflow.set_experiment("mlflow-pymc-test-suite-optimizer-result")

    with mlflow.start_run() as run:
        log_optimizer_result(idata)
        log_approximate_diagnostics(idata)

    _, params, _, _, _ = get_run_data(run.info.run_id)

    assert params["optimizer_objective"] == "12.5"
    assert params["optimizer_success"] == "True"
    assert params["optimizer_message"] == "Optimization terminated successfully."
    assert not any(
        key in params
        for key in (
            "optimizer_iterations",
            "optimizer_function_evaluations",
            "optimizer_gradient_evaluations",
            "optimizer_status",
            "optimizer_method",
        )
    )


def test_log_optimizer_result_without_the_group() -> None:
    """No ``optimizer_result`` group, nothing logged, no error."""
    idata = xr.DataTree.from_dict({"posterior": predictive_dataset()})
    mlflow.set_experiment("mlflow-pymc-test-suite-optimizer-result-absent")

    with mlflow.start_run() as run:
        log_optimizer_result(idata)
        log_approximate_diagnostics(idata)

    assert get_run_data(run.info.run_id).params == {}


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
