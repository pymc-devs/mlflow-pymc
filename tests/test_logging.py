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
import json
import logging
import os
from collections import namedtuple
from importlib import metadata
from pathlib import Path

import arviz as az
import graphviz
import mlflow
import mlflow.artifacts
import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytest
import xarray as xr
from conftest import rng
from mlflow.client import MlflowClient
from mlflow.data.schema import TensorDatasetSchema

import mlflow_pymc
from mlflow_pymc import (
    log_arviz_summary,
    log_convergence_metrics,
    log_inference_data,
    log_likelihood_type,
    log_metadata,
    log_model_derived_info,
    log_model_graph,
    log_sample_diagnostics,
    log_types_of_parameters,
    log_versions,
)
from mlflow_pymc.idata import load_idata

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


def parsed_schema(dataset) -> list[tuple[str, tuple[int, ...]]]:
    """The schema as MLflow stores it, i.e. through JSON and back."""
    schema = TensorDatasetSchema.from_dict(json.loads(dataset.schema))
    return [(spec.name, spec.shape) for spec in schema.features.inputs]


def make_model_data_tree(
    constant_data: dict[str, np.ndarray] | None = None,
    observed_data: dict[str, np.ndarray] | None = None,
) -> xr.DataTree:
    """Build a DataTree of model data without sampling, for direct tests."""

    def to_dataset(arrays: dict[str, np.ndarray]) -> xr.Dataset:
        return xr.Dataset(
            {
                name: (
                    tuple(f"{name}_dim_{i}" for i in range(values.ndim)),
                    values,
                )
                for name, values in arrays.items()
            }
        )

    return xr.DataTree.from_dict(
        {
            "constant_data": to_dataset(constant_data or {}),
            "observed_data": to_dataset(observed_data or {}),
        }
    )


def test_datatree_dataset_schema() -> None:
    tree = make_model_data_tree(
        constant_data={"n_obs": np.array(5.0), "channel_data": np.ones((4, 2))},
        observed_data={"obs": np.zeros(15)},
    )

    dataset = mlflow_pymc.DataTreeDataset("inference_data", tree)

    assert dataset.name == "inference_data"
    assert [(spec.name, spec.shape) for spec in dataset.schema.inputs] == [
        ("constant_data/n_obs", ()),
        ("constant_data/channel_data", (4, 2)),
        ("observed_data/obs", (15,)),
    ]


def test_datatree_dataset_digest() -> None:
    tree = make_model_data_tree(observed_data={"obs": np.zeros(15)})
    same = mlflow_pymc.DataTreeDataset(
        "a", make_model_data_tree(observed_data={"obs": np.zeros(15)})
    )
    changed = mlflow_pymc.DataTreeDataset(
        "a", make_model_data_tree(observed_data={"obs": np.ones(15)})
    )

    assert mlflow_pymc.DataTreeDataset("a", tree).digest == same.digest
    assert mlflow_pymc.DataTreeDataset("a", tree).digest != changed.digest


def test_datatree_dataset_digest_object_arrays() -> None:
    """Object arrays hash their values, not memory addresses."""
    first = mlflow_pymc.DataTreeDataset(
        "a",
        make_model_data_tree(
            constant_data={"labels": np.array(["tv", "radio"], dtype=object)}
        ),
    )
    second = mlflow_pymc.DataTreeDataset(
        "a",
        make_model_data_tree(
            constant_data={"labels": np.array(["tv", "radio"], dtype=object)}
        ),
    )
    changed = mlflow_pymc.DataTreeDataset(
        "a",
        make_model_data_tree(
            constant_data={"labels": np.array(["tv", "press"], dtype=object)}
        ),
    )

    assert first.digest == second.digest
    assert first.digest != changed.digest


def test_datatree_dataset_digest_schema() -> None:
    """The digest changes when the schema changes, e.g. a renamed variable."""
    same = mlflow_pymc.DataTreeDataset(
        "a", make_model_data_tree(observed_data={"obs": np.zeros(15)})
    )
    renamed = mlflow_pymc.DataTreeDataset(
        "a", make_model_data_tree(observed_data={"obs_renamed": np.zeros(15)})
    )

    assert same.digest != renamed.digest


def test_datatree_dataset_no_variables_raises() -> None:
    tree = make_model_data_tree()

    with pytest.raises(ValueError, match="No variables found"):
        mlflow_pymc.DataTreeDataset("inference_data", tree)


def test_datatree_dataset_profile() -> None:
    """The profile carries the variables' shapes, keyed by group."""
    ds = xr.Dataset(
        {"channel_data": (("date", "channel"), np.ones((4, 2)))},
        coords={
            "date": pd.date_range("2023-01-01", periods=4),
            "channel": ["tv", "radio"],
        },
    )
    tree = xr.DataTree.from_dict({"constant_data": ds, "observed_data": xr.Dataset()})

    dataset = mlflow_pymc.DataTreeDataset("inference_data", tree)

    assert dataset.profile == {
        "vars": {"constant_data": {"channel_data": [4, 2]}, "observed_data": {}},
    }
    assert json.loads(json.dumps(dataset.profile)) == dataset.profile


def test_datatree_dataset_source() -> None:
    """The source records the code lineage, like ``from_numpy`` does."""
    tree = make_model_data_tree(observed_data={"obs": np.zeros(3)})
    dataset = mlflow_pymc.DataTreeDataset("inference_data", tree)

    source = dataset.source
    assert source._get_source_type() == "code"
    tags = source.to_dict()["tags"]
    assert "mlflow.source.name" in tags
    assert "mlflow.source.type" in tags


def test_datatree_dataset_string_dtype() -> None:
    """Sized string dtypes are logged as object in the schema."""
    tree = make_model_data_tree(
        constant_data={"labels": np.array(["tv", "radio"], dtype="<U8")}
    )

    dataset = mlflow_pymc.DataTreeDataset("inference_data", tree)

    assert [str(spec) for spec in dataset.schema.inputs] == [
        "'constant_data/labels': Tensor('object', (2,))"
    ]


def test_datatree_dataset_groups_selection() -> None:
    tree = make_model_data_tree(constant_data={"n_obs": np.array(5.0)})
    tree["posterior"] = xr.DataTree.from_dict(
        {"/": xr.Dataset({"mu": ("chain", [0.0])})}
    )

    dataset = mlflow_pymc.DataTreeDataset(
        "inference_data", tree, groups=("constant_data", "posterior")
    )

    assert dataset.profile == {
        "vars": {
            "constant_data": {"n_obs": []},
            "posterior": {"mu": [1]},
        },
    }
    assert "posterior/mu" in str(dataset.schema)


def test_log_metadata_string_groups() -> None:
    """A single group passed as a string selects that group, not nothing."""
    tree = make_model_data_tree(observed_data={"obs": np.zeros(15)})

    mlflow.set_experiment("mlflow-pymc-test-suite-string-groups")
    with mlflow.start_run() as run:
        mlflow_pymc.log_metadata(model=None, idata=tree, groups="observed_data")

    profile = json.loads(get_run_data(run.info.run_id).inputs[0].dataset.profile)
    assert profile == {"vars": {"observed_data": {"obs": [15]}}}


def test_log_metadata_direct_tree() -> None:
    tree = make_model_data_tree(
        constant_data={"n_obs": np.array(5.0)},
        observed_data={"obs": np.zeros(15)},
    )

    mlflow.set_experiment("mlflow-pymc-test-suite-direct-tree")
    with mlflow.start_run() as run:
        mlflow_pymc.log_metadata(model=None, idata=tree)

    inputs = get_run_data(run.info.run_id).inputs

    assert len(inputs) == 1
    dataset = inputs[0].dataset
    assert dataset.name == "inference_data"
    assert parsed_schema(dataset) == [
        ("constant_data/n_obs", ()),
        ("observed_data/obs", (15,)),
    ]
    assert json.loads(dataset.profile) == {
        "vars": {
            "constant_data": {"n_obs": []},
            "observed_data": {"obs": [15]},
        },
    }


def test_log_metadata_scalar_data() -> None:
    """A scalar ``pm.Data`` keeps its 0-d shape in the logged schema."""
    tree = make_model_data_tree(
        constant_data={"n_obs": np.array(5.0)},
        observed_data={"obs": np.ones(5)},
    )

    mlflow.set_experiment("mlflow-pymc-test-suite-scalar-data")
    with mlflow.start_run() as run:
        log_metadata(model=None, idata=tree)

    inputs = get_run_data(run.info.run_id).inputs

    assert len(inputs) == 1
    dataset = inputs[0].dataset
    assert parsed_schema(dataset) == [
        ("constant_data/n_obs", ()),
        ("observed_data/obs", (5,)),
    ]


def test_log_metadata_groups_parameter() -> None:
    tree = make_model_data_tree(observed_data={"obs": np.zeros(15)})
    tree["prior_predictive"] = xr.DataTree.from_dict(
        {"/": xr.Dataset({"obs": (("chain", "draw", "obs_dim"), np.zeros((1, 7, 15)))})}
    )

    mlflow.set_experiment("mlflow-pymc-test-suite-groups")
    with mlflow.start_run() as run:
        mlflow_pymc.log_metadata(
            model=None,
            idata=tree,
            groups=("observed_data", "prior_predictive"),
        )

    profile = json.loads(get_run_data(run.info.run_id).inputs[0].dataset.profile)
    assert profile["vars"] == {
        "observed_data": {"obs": [15]},
        "prior_predictive": {"obs": [1, 7, 15]},
    }


def test_log_metadata_skips_when_no_data() -> None:
    tree = make_model_data_tree()

    mlflow.set_experiment("mlflow-pymc-test-suite-direct-tree-empty")
    with mlflow.start_run() as run:
        mlflow_pymc.log_metadata(model=None, idata=tree)

    assert get_run_data(run.info.run_id).inputs == []


def test_multi_likelihood_type(multi_likelihood_model) -> None:
    mlflow.set_experiment("mlflow-pymc-test-suite-multi-likelihood")
    with mlflow.start_run() as run:
        log_likelihood_type(multi_likelihood_model)

    run_id = run.info.run_id
    run_data = get_run_data(run_id)

    assert run_data.params == {
        "observed_RVs_types": "['Normal', 'Gamma']",
    }


def test_dims_censored_likelihood_type() -> None:
    """`pymc.dims` builds a censored variable as a clip, not as a CensoredRV.

    There is no distribution name on the op to read, so the name has to come
    from the shape of the graph instead.
    """
    coords = {"T": np.arange(3)}
    with pm.Model(coords=coords) as model:
        pmd.Censored(
            "y",
            pmd.Normal.dist(mu=0, sigma=1),
            lower=0,
            upper=None,
            dims=("T",),
            observed=pmd.as_xtensor(np.ones(3), dims=("T",)),
        )

    mlflow.set_experiment("mlflow-pymc-test-suite-dims-censored")
    with mlflow.start_run() as run:
        log_likelihood_type(model)

    assert get_run_data(run.info.run_id).params == {"likelihood": "Censored"}


def test_log_types_of_parameters() -> None:
    with pm.Model() as model:
        mu = pm.Normal("mu")
        sigma = pm.HalfNormal("sigma")
        pm.Normal("obs", mu=mu, sigma=sigma, observed=np.ones(3))
        pm.Deterministic("double_mu", 2 * mu)
        pm.Potential("penalty", mu ** 2)

    mlflow.set_experiment("mlflow-pymc-test-suite-types-of-parameters")
    with mlflow.start_run() as run:
        log_types_of_parameters(model)

    assert get_run_data(run.info.run_id).params == {
        "n_free_RVs": "2",
        "n_observed_RVs": "1",
        "n_deterministics": "1",
        "n_potentials": "1",
    }


def test_log_model_derived_info(model_with_likelihood) -> None:
    mlflow.set_experiment("mlflow-pymc-test-suite-model-derived-info")
    with mlflow.start_run() as run:
        log_model_derived_info(model_with_likelihood)

    run_data = get_run_data(run.info.run_id)

    assert run_data.params["n_free_RVs"] == "2"
    assert run_data.params["n_observed_RVs"] == "1"
    assert run_data.params["n_deterministics"] == "0"
    assert run_data.params["n_potentials"] == "0"
    assert run_data.params["likelihood"] == "Normal"

    assert set(run_data.artifacts) == {
        "coords.json",
        "model_graph.pdf",
        "model_repr.txt",
    }


@pytest.mark.parametrize(
    "to_patch, side_effect, expected_info_message",
    [
        (
            "pymc.model_to_graphviz",
            ImportError("No module named 'graphviz'"),
            "Unable to render the model graph. Please install the graphviz package."
            " No module named 'graphviz'",
        ),
        (
            "graphviz.graphs.Digraph.render",
            Exception("Unknown error occurred"),
            "Unable to render the model graph. Unknown error occurred",
        ),
        (
            "pymc.model_to_graphviz",
            ValueError("lam < 0 or lam contains NaNs"),
            "Unable to render the model graph. lam < 0 or lam contains NaNs",
        ),
        # `graph.render` saves the DOT source before it invokes `dot`, so
        # patching below `save` checks that a failed render leaves no file.
        (
            "graphviz.backend.rendering.render",
            graphviz.ExecutableNotFound(["dot"]),
            f"Unable to render the model graph. {graphviz.ExecutableNotFound(['dot'])}",
        ),
    ],
    ids=["no_graphviz", "render_error", "graph_creation_error", "dot_missing"],
)
def test_log_model_graph_no_graphviz(
    caplog,
    mocker,
    monkeypatch,
    model_with_likelihood,
    tmp_path,
    to_patch,
    side_effect,
    expected_info_message,
) -> None:
    monkeypatch.chdir(tmp_path)
    mocker.patch(
        to_patch,
        side_effect=side_effect,
    )
    with mlflow.start_run() as run:
        with caplog.at_level(logging.INFO, logger="mlflow_pymc.logging"):
            log_model_graph(model_with_likelihood, "model_graph")

    assert not list(tmp_path.glob("model_graph*"))

    # Only inspect records emitted by mlflow_pymc itself. caplog's handler is
    # attached to the root logger, so it also captures unrelated INFO logs from
    # third-party libraries (e.g. MLflow's "Creating initial MLflow database
    # tables..." emitted on first backend-store creation), which would otherwise
    # make this assertion order-dependent and flaky.
    messages = [
        record.message
        for record in caplog.records
        if record.name == "mlflow_pymc.logging"
    ]
    assert messages == [
        expected_info_message,
    ]

    run_id = run.info.run_id
    artifacts = get_run_data(run_id)[-1]

    assert artifacts == []


@pytest.fixture(scope="function")
def mock_idata() -> xr.DataTree:
    chains = 4
    draws = 100
    coords = {
        "chain": np.arange(chains),
        "draw": np.arange(draws),
    }
    posterior = xr.Dataset(
        data_vars={
            "mu": (("chain", "draw"), rng.random(size=(chains, draws))),
            "sigma": (("chain", "draw"), rng.random(size=(chains, draws))),
        },
        coords=coords,
    )
    sample_stats = xr.Dataset(
        data_vars={
            "diverging": (
                ("chain", "draw"),
                rng.integers(0, 2, size=(chains, draws)),
            ),
            "energy": (("chain", "draw"), rng.random(size=(chains, draws))),
        },
        coords=coords,
    )
    return xr.DataTree.from_dict(
        {"/posterior": posterior, "/sample_stats": sample_stats},
    )


@pytest.mark.parametrize("selected_group", ["posterior", "sample_stats"])
def test_log_sample_diagnostics_missing_group(mock_idata, selected_group: str) -> None:
    idata = xr.DataTree.from_dict({f"/{selected_group}": mock_idata[selected_group]})
    missing_group = "sample_stats" if selected_group == "posterior" else "posterior"
    match = rf"DataTree object does not contain the group {missing_group}."
    with pytest.raises(KeyError, match=match):
        log_sample_diagnostics(idata)


@pytest.mark.parametrize("prefix", ["", "out/"], ids=["name", "missing_dir"])
def test_arviz_summary_written_outside_working_directory(
    mock_idata, monkeypatch, tmp_path, prefix
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "summary.html").write_text("user data")

    with mlflow.start_run() as run:
        log_arviz_summary(mock_idata, f"{prefix}summary.html")

    assert get_run_data(run.info.run_id)[-1] == ["summary.html"]
    assert (tmp_path / "summary.html").read_text() == "user data"
    assert not (tmp_path / "out").exists()


def test_arviz_summary_log_failure_writes_no_file(
    mock_idata, mocker, monkeypatch, tmp_path
) -> None:
    monkeypatch.chdir(tmp_path)
    mocker.patch("mlflow.log_artifact", side_effect=RuntimeError("upload failed"))

    with pytest.raises(RuntimeError, match="upload failed"):
        log_arviz_summary(mock_idata, "summary.html")

    assert not list(tmp_path.iterdir())


def test_model_graph_log_failure_writes_no_file(
    model_with_likelihood, mocker, monkeypatch, tmp_path
) -> None:
    monkeypatch.chdir(tmp_path)
    log_artifact = mocker.patch(
        "mlflow.log_artifact", side_effect=RuntimeError("upload failed")
    )

    with pytest.raises(RuntimeError, match="upload failed"):
        log_model_graph(model_with_likelihood, "model_graph")

    (logged,) = log_artifact.call_args.args
    assert Path(logged).name == "model_graph.pdf"
    assert not Path(logged).exists()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "path",
    ["", ".", "reports/..", "reports/"],
    ids=["empty", "dot", "parent", "trailing_sep"],
)
def test_artifact_path_without_file_name_raises(
    model_with_likelihood, mock_idata, path
) -> None:
    with pytest.raises(ValueError, match="must end in a file name"):
        log_model_graph(model_with_likelihood, path)
    with pytest.raises(ValueError, match="must end in a file name"):
        log_arviz_summary(mock_idata, path)


@pytest.fixture
def small_idata() -> xr.DataTree:
    posterior = xr.Dataset(
        {"mu": (("chain", "draw"), rng.normal(size=(2, 5)))},
        coords={"chain": [0, 1], "draw": np.arange(5)},
    )
    tree = xr.DataTree.from_dict({"/posterior": posterior})
    tree.attrs["model_id"] = "abc123"
    return tree


@pytest.mark.parametrize("artifact", ["idata.nc", "idata.zarr"], ids=["netcdf", "zarr"])
def test_log_inference_data_round_trips_through_mlflow(
    small_idata, tmp_path, artifact
) -> None:
    # A stale store at the target path must not break the write.
    (tmp_path / "idata.zarr").mkdir()

    with mlflow.start_run() as run:
        log_inference_data(small_idata, save_file=tmp_path / artifact)

    # Only the stale store is left behind.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["idata.zarr"]
    downloaded = mlflow.artifacts.download_artifacts(
        run_id=run.info.run_id,
        artifact_path=artifact,
        dst_path=str(tmp_path / "download"),
    )
    xr.testing.assert_identical(load_idata(downloaded).load(), small_idata)


def test_log_inference_data_requires_existing_parent(small_idata, tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Parent directory"):
        log_inference_data(small_idata, save_file=tmp_path / "missing" / "idata.nc")


def test_log_inference_data_uses_file_name_as_artifact_name(
    small_idata, tmp_path
) -> None:
    (tmp_path / "sub").mkdir()

    with mlflow.start_run() as run:
        log_inference_data(small_idata, save_file=tmp_path / "sub" / "idata.nc")

    assert [f.path for f in MlflowClient().list_artifacts(run.info.run_id)] == [
        "idata.nc"
    ]
    assert list((tmp_path / "sub").iterdir()) == []


@pytest.mark.parametrize(
    ("artifact", "locked"),
    [("idata.nc", "idata.nc"), ("idata.zarr", "zarr.json")],
    ids=["netcdf", "zarr"],
)
def test_log_inference_data_tolerates_an_undeletable_temp_file(
    small_idata, tmp_path, monkeypatch, artifact, locked
) -> None:
    # Windows can keep a just-written file open past the upload; the fit must
    # not fail over a leftover temp dir once the artifact is logged.
    real_unlink = os.unlink

    def unlink(path, *args, **kwargs):
        if os.path.basename(str(path)) == locked:
            raise PermissionError(f"simulated lock on {path}")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)

    with mlflow.start_run() as run:
        log_inference_data(small_idata, save_file=tmp_path / artifact)

    assert [f.path for f in MlflowClient().list_artifacts(run.info.run_id)] == [
        artifact
    ]
    (leftover,) = tmp_path.iterdir()
    assert leftover.name.startswith(".mlflow_pymc_idata_")


def test_log_versions_logs_only_installed_idata_backends(monkeypatch) -> None:
    real_version = metadata.version

    def version_without_zarr(package: str) -> str:
        if package == "zarr":
            raise metadata.PackageNotFoundError(package)
        if package == "netCDF4":
            return "1.7.2"
        return real_version(package)

    monkeypatch.setattr(mlflow_pymc.logging.metadata, "version", version_without_zarr)

    with mlflow.start_run() as run:
        log_versions()

    params = get_run_data(run.info.run_id).params
    assert params["mlflow_version"] == mlflow.__version__
    assert params["pymc_version"] == pm.__version__
    assert params["pytensor_version"] == real_version("pytensor")
    assert params["xarray_version"] == xr.__version__
    assert params["netcdf4_version"] == "1.7.2"
    assert params["h5netcdf_version"] == real_version("h5netcdf")
    assert "zarr_version" not in params


@pytest.fixture(scope="function")
def separated_chains_idata() -> xr.DataTree:
    """A four-chain trace whose later chains sit far from the first.

    The offsets make the R-hat of the shared variables large while the
    draws stay seeded and cheap, so the logged metrics can be checked
    against a trace that was built to fail convergence.
    """
    chains = 4
    draws = 100
    offset = np.arange(chains)[:, None] * 50.0
    posterior = xr.Dataset(
        data_vars={
            "mu": (("chain", "draw"), rng.normal(size=(chains, draws)) + offset),
            "sigma": (("chain", "draw"), np.exp(rng.normal(size=(chains, draws)))),
        },
        coords={"chain": np.arange(chains), "draw": np.arange(draws)},
    )
    return xr.DataTree.from_dict({"/posterior": posterior})


def direct_convergence_metrics(idata: xr.DataTree) -> dict[str, float]:
    """The metric values as the direct ArviZ diagnostics compute them."""
    posterior = idata["posterior"].dataset
    return {
        "rhat_max": float(az.rhat(posterior, method="rank").to_dataarray().max()),
        "ess_bulk_min": float(az.ess(posterior, method="bulk").to_dataarray().min()),
        "ess_tail_min": float(az.ess(posterior, method="tail").to_dataarray().min()),
    }


def test_log_convergence_metrics(separated_chains_idata) -> None:
    # The offset chains guarantee a bad R-hat, so a wiring mistake that
    # logged the wrong metric or an empty summary cannot pass silently.
    direct = direct_convergence_metrics(separated_chains_idata)
    assert direct["rhat_max"] > 1.5

    mlflow.set_experiment("mlflow-pymc-test-suite-convergence")
    with mlflow.start_run() as run:
        log_convergence_metrics(separated_chains_idata)

    metrics = get_run_data(run.info.run_id).metrics

    assert metrics == direct
    # The direct values also agree with the raw summary table, which
    # needs the string "none": round_to=None falls back to rcParams.
    df_summary = az.summary(separated_chains_idata, round_to="none")
    assert metrics["rhat_max"] == df_summary["r_hat"].max()
    assert metrics["ess_bulk_min"] == df_summary["ess_bulk"].min()
    assert metrics["ess_tail_min"] == df_summary["ess_tail"].min()


def test_log_convergence_metrics_single_chain_skips_nan() -> None:
    """ArviZ reports NaN ``r_hat`` for a single chain; the metric is skipped."""
    posterior = xr.Dataset(
        {"mu": (("chain", "draw"), rng.normal(size=(1, 50)))},
        coords={"chain": [0], "draw": np.arange(50)},
    )
    idata = xr.DataTree.from_dict({"/posterior": posterior})
    assert np.isnan(az.rhat(posterior, method="rank").to_dataarray()).all()

    mlflow.set_experiment("mlflow-pymc-test-suite-convergence-single-chain")
    with mlflow.start_run() as run:
        log_convergence_metrics(idata)

    metrics = get_run_data(run.info.run_id).metrics

    assert "rhat_max" not in metrics
    assert "ess_bulk_min" in metrics
    assert "ess_tail_min" in metrics


@pytest.mark.parametrize(
    "diagnostics, expected",
    [
        pytest.param(
            (
                # An infinite R-hat makes `rhat_max` itself infinite.
                xr.Dataset({"mu": np.inf, "sigma": 1.01}),
                # A NaN entry does not stop the finite minimum.
                xr.Dataset({"mu": np.nan, "sigma": 400.0}),
                xr.Dataset({"mu": 300.0, "sigma": 250.0}),
            ),
            {"ess_bulk_min": 400.0, "ess_tail_min": 250.0},
            id="inf-max-skipped",
        ),
        pytest.param(
            (
                xr.Dataset({"mu": np.nan}),
                xr.Dataset({"mu": np.inf}),
                xr.Dataset({"mu": np.nan}),
            ),
            {},
            id="all-non-finite",
        ),
    ],
)
def test_log_convergence_metrics_skips_nonfinite(mocker, diagnostics, expected) -> None:
    """NaN and inf never reach the tracking store, the finite ones do."""
    rhat_ds, ess_bulk_ds, ess_tail_ds = diagnostics
    mocker.patch("mlflow_pymc.logging.az.rhat", return_value=rhat_ds)
    # az.ess is called for bulk and then tail, in that order.
    mocker.patch("mlflow_pymc.logging.az.ess", side_effect=[ess_bulk_ds, ess_tail_ds])
    idata = xr.DataTree.from_dict(
        {"/posterior": xr.Dataset({"mu": (("chain", "draw"), np.zeros((1, 1)))})}
    )

    mlflow.set_experiment("mlflow-pymc-test-suite-convergence-nonfinite")
    with mlflow.start_run() as run:
        log_convergence_metrics(idata)

    assert get_run_data(run.info.run_id).metrics == expected


def test_arviz_summary_logs_convergence_metrics(mock_idata) -> None:
    """The metrics alongside the artifact are the direct-computation values."""

    mlflow.set_experiment("mlflow-pymc-test-suite-summary-metrics")
    with mlflow.start_run() as run:
        log_arviz_summary(mock_idata, "summary.html")

    metrics = get_run_data(run.info.run_id).metrics

    assert metrics == direct_convergence_metrics(mock_idata)
    assert get_run_data(run.info.run_id).artifacts == ["summary.html"]


def test_convergence_metrics_identical_across_paths(separated_chains_idata) -> None:
    """The standalone helper and the alongside-artifact path agree exactly.

    One computation backs each metric name, so a run whose summary
    artifact carries the metrics and one that logs them standalone end
    up with the same numbers, on a trace built to fail convergence.
    """
    mlflow.set_experiment("mlflow-pymc-test-suite-convergence-identical")
    with mlflow.start_run() as standalone:
        log_convergence_metrics(separated_chains_idata)
    with mlflow.start_run() as alongside:
        log_arviz_summary(separated_chains_idata, "summary.html")

    standalone_metrics = get_run_data(standalone.info.run_id).metrics
    alongside_metrics = get_run_data(alongside.info.run_id).metrics

    assert standalone_metrics == alongside_metrics
    assert standalone_metrics == direct_convergence_metrics(separated_chains_idata)


def test_arviz_summary_convergence_metrics_opt_out(mock_idata) -> None:
    mlflow.set_experiment("mlflow-pymc-test-suite-summary-no-metrics")
    with mlflow.start_run() as run:
        log_arviz_summary(mock_idata, "summary.html", convergence_metrics=False)

    assert get_run_data(run.info.run_id).metrics == {}
