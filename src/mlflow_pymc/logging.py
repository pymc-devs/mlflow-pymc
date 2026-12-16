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
"""MLflow logging utilities for PyMC models.

This module provides utilities to log various aspects of PyMC models to MLflow.

The logging utilities (adapted from ``pymc_marketing.mlflow``) are the
building blocks other integrations compose.

The functions log model derived information, sampler diagnostics, the data
used in the model, and DataTree objects:

- :func:`log_versions`: Log the versions of PyMC, PyTensor, ArviZ, xarray,
  MLflow and the idata backends to MLflow.
- :func:`log_model_derived_info`: Log types of parameters, coords, model graph, etc.
- :func:`log_sample_diagnostics`: Log information derived from the DataTree object.
- :func:`log_elbo_history`: Log the ELBO history of a variational approximation.
- :func:`log_approximation_info`: Log the class and parameter count of a
  variational approximation.
- :func:`log_arviz_summary`: Log table of summary statistics about estimated parameters
- :func:`log_convergence_metrics`: Log run-level convergence metrics computed
  directly with the ArviZ r-hat and ESS diagnostics
- :func:`log_optimizer_result`: Log the optimizer result behind an approximate fit.
- :func:`log_approximate_diagnostics`: Log optimizer-based diagnostics of an
  approximate fit.
- :func:`log_metadata`: Log the metadata of the data used in the model.
- :func:`log_inference_data`: Log the DataTree as ``idata.nc`` or ``idata.zarr``.

Examples
--------
Logging model derived information for a PyMC model:

.. code-block:: python

    import mlflow

    import pymc as pm

    from mlflow_pymc import log_model_derived_info

    # Usual PyMC model code
    with pm.Model() as model:
        mu = pm.Normal("mu", mu=0, sigma=1)
        obs = pm.Normal("obs", mu=mu, sigma=1, observed=[1, 2, 3])

    # Incorporate into MLflow workflow
    mlflow.set_experiment("PyMC Experiment")

    with mlflow.start_run():
        log_model_derived_info(model)
        idata = pm.sample(model=model)

"""

import hashlib
import json
import logging
import os
import tempfile
import time
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
import pymc as pm
import pytensor.scalar as ps
import xarray as xr
from pymc.model.core import Model

try:
    import mlflow
except ImportError:  # pragma: no cover
    msg = "This module requires mlflow. Install using `pip install mlflow`"
    raise ImportError(msg)

from mlflow.data.code_dataset_source import CodeDatasetSource
from mlflow.data.dataset import Dataset
from mlflow.data.schema import TensorDatasetSchema
from mlflow.entities import Metric
from mlflow.tracking import MlflowClient
from mlflow.tracking.context.registry import resolve_tags
from mlflow.types.schema import Schema, TensorSpec
from packaging import version

from mlflow_pymc.idata import save_idata

logger = logging.getLogger(__name__)

# ``DataTreeDataset`` records its schema and profile by overriding ``Dataset.to_dict``,
# which only became the hook ``log_input`` reads in mlflow 2.11.0.
if version.parse(mlflow.__version__) < version.parse("2.11.0"):
    raise ImportError("mlflow_pymc requires mlflow>=2.11.0")

_IDATA_BACKENDS = ("zarr", "netCDF4", "h5netcdf")


def _convergence_metrics_values(
    idata: xr.DataTree, var_names: list[str] | None = None
) -> dict[str, float]:
    """Compute the run-level convergence metric values from the trace.

    The values come from three direct ArviZ calls (``az.rhat`` with
    ``method="rank"``, ``az.ess`` with ``method="bulk"`` and
    ``method="tail"``) reduced over the posterior data variables, not
    from ``az.summary``. The summary's default presentation rounds —
    effective sample sizes are rounded down to integers and ``r_hat``
    follows ``rcParams["stats.round_to"]`` — and its raw numbers only
    appear with ``round_to="none"`` (a string; ``round_to=None`` falls
    back to rcParams), so reading the metrics off the table would mix
    rounded and unrounded numbers. The direct calls also skip building
    the full table, which the extremes do not need.

    A metric whose extreme is not finite (NaN ``r_hat`` for a single
    chain, for instance) is left out of the result instead of logged.

    Raises
    ------
    KeyError
        If ``idata`` does not contain the group posterior.
    """
    if "posterior" not in idata:
        raise KeyError("DataTree object does not contain the group posterior.")

    posterior = idata["posterior"].dataset
    datasets = {
        "rhat_max": az.rhat(posterior, var_names=var_names, method="rank"),
        "ess_bulk_min": az.ess(posterior, var_names=var_names, method="bulk"),
        "ess_tail_min": az.ess(posterior, var_names=var_names, method="tail"),
    }

    metrics = {}
    for name, dataset in datasets.items():
        how = "max" if name == "rhat_max" else "min"
        value = float(getattr(dataset.to_dataarray(), how)())
        if np.isfinite(value):
            metrics[name] = value
    return metrics


def log_convergence_metrics(
    idata: xr.DataTree,
    var_names: list[str] | None = None,
) -> None:
    """Log run-level convergence metrics to MLflow.

    Logs ``rhat_max`` (the maximum R-hat across parameters),
    ``ess_bulk_min`` (the minimum bulk effective sample size) and
    ``ess_tail_min`` (the minimum tail effective sample size) as MLflow
    metrics, so runs can be sorted and filtered by convergence in the
    MLflow UI. The values are computed directly from the trace with the
    ArviZ diagnostics (``az.rhat(method="rank")``,
    ``az.ess(method="bulk")``, ``az.ess(method="tail")``), not read off
    ``az.summary``, whose default presentation rounds: this way every
    path that logs these metric names logs the same unrounded numbers.
    :func:`log_arviz_summary` logs them alongside the summary artifact
    by default, from this same computation.

    A non-finite value is not logged instead of raising, so a metric
    that is undefined for the trace at hand (NaN ``r_hat`` for a single
    chain, for instance) never fails a finished run.

    Parameters
    ----------
    idata : xr.DataTree
        The DataTree object returned by the sampling method. Its
        ``posterior`` group provides the draws.
    var_names : list[str], optional
        The names of the variables to include, as in ``az.summary``.
        Default is all the variables in the posterior group.

    """
    metrics = _convergence_metrics_values(idata, var_names)
    if metrics:
        mlflow.log_metrics(metrics)


def _artifact_file_name(path: str | Path) -> str:
    """Return the file name in ``path``, which a logger uses as the artifact name."""
    name = Path(path).name
    if name in ("", "..") or str(path).endswith(("/", os.sep)):
        raise ValueError(f"path must end in a file name; got {str(path)!r}.")
    return name


def log_arviz_summary(
    idata: xr.DataTree,
    path: str | Path,
    var_names: list[str] | None = None,
    convergence_metrics: bool = True,
    **summary_kwargs,
) -> None:
    """Log the ArviZ summary as an artifact on MLflow.

    The summary table is rendered from ``az.summary``. The run-level
    convergence metrics (``rhat_max``, ``ess_bulk_min``,
    ``ess_tail_min``) logged alongside it come from the same direct
    ArviZ computation as :func:`log_convergence_metrics` — not from the
    summary table, whose default presentation rounds — unless
    ``convergence_metrics=False``.

    The HTML file is written to a temporary directory that is removed afterwards,
    also when the upload fails, so nothing is left in the working directory.

    Parameters
    ----------
    idata : xr.DataTree
        The DataTree object returned by the sampling method.
    path : str | Path
        File name of the logged artifact, such as ``"summary.html"``. Any directory
        part is ignored.
    var_names : list[str], optional
        The names of the variables to include in the summary. Default is
        all the variables in the DataTree object.
    convergence_metrics : bool, optional
        Whether to also log the convergence metrics computed directly
        from the trace. Default is True.
    summary_kwargs : dict
        Additional keyword arguments to pass to `az.summary`.

    Raises
    ------
    ValueError
        If ``path`` does not end in a file name.

    """
    name = _artifact_file_name(path)
    df_summary = az.summary(idata, var_names=var_names, **summary_kwargs)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / name
        df_summary.to_html(tmp_path)
        mlflow.log_artifact(str(tmp_path))
    if convergence_metrics:
        metrics = _convergence_metrics_values(idata, var_names)
        if metrics:
            mlflow.log_metrics(metrics)


def _schema_dtype(dtype: np.dtype) -> np.dtype:
    """Map an array dtype to a dtype ``TensorSpec`` accepts.

    ``TensorSpec`` rejects sized flexible string and bytes dtypes (``<U``, ``S``),
    so they are logged as ``object`` instead.
    """
    if dtype.char in "US":
        return np.dtype(object)
    return dtype


class DataTreeDataset(Dataset):
    """A dataset wrapping an ``xr.DataTree`` of PyMC model data.

    Unlike ``mlflow.data.from_numpy``, the schema is built explicitly, so scalars
    (0-d arrays) are represented truthfully and no inference is attempted. One
    tensor spec is created per variable of the selected groups, named
    ``"<group>/<var>"`` with the variable's original shape. The profile carries
    the variables' shapes (``vars``); the coordinates and values themselves are
    in the logged ``idata`` artifact.
    """

    def __init__(
        self,
        name: str,
        tree: xr.DataTree,
        groups: Sequence[str] = ("constant_data", "observed_data"),
    ) -> None:
        if isinstance(groups, str):
            groups = (groups,)
        self._tree = tree
        self._groups = tuple(group for group in groups if group in tree)
        specs = [
            TensorSpec(_schema_dtype(array.dtype), array.shape, f"{group}/{var_name}")
            for group in self._groups
            for var_name, array in tree[group].data_vars.items()
        ]
        if not specs:
            msg = f"No variables found in the selected groups: {groups}"
            raise ValueError(msg)
        self._schema = Schema(specs)
        super().__init__(source=CodeDatasetSource(tags=resolve_tags()), name=name)

    def _compute_digest(self) -> str:
        hasher = hashlib.sha256()
        hasher.update(str(self._schema).encode())
        for group in self._groups:
            for var_name, array in self._tree[group].data_vars.items():
                hasher.update(f"{group}/{var_name}".encode())
                values = array.to_numpy()
                if values.dtype.kind == "O":
                    # Object arrays hash memory addresses; hash their strings.
                    values = values.astype(str)
                hasher.update(np.ascontiguousarray(values))
        return hasher.hexdigest()[:8]

    def to_dict(self) -> dict[str, str]:
        """Serialize the dataset, including its schema and profile."""
        tensor_schema = TensorDatasetSchema(features=self._schema)
        return {
            **super().to_dict(),
            "schema": json.dumps(tensor_schema.to_dict()),
            "profile": json.dumps(self.profile),
        }

    @property
    def schema(self) -> Schema:
        """The explicit schema, one tensor spec per model-data variable."""
        return self._schema

    @property
    def profile(self) -> dict[str, Any]:
        """The variables' shapes, keyed by group."""
        return {
            "vars": {
                group: {
                    var_name: list(array.shape)
                    for var_name, array in self._tree[group].data_vars.items()
                }
                for group in self._groups
            },
        }


def log_metadata(
    model: Model | None,
    idata: xr.DataTree,
    groups: Sequence[str] = ("constant_data", "observed_data"),
) -> None:
    """Log the metadata of the data used in the model to MLflow.

    The given ``idata`` groups are logged as a single :class:`DataTreeDataset`
    with an explicit schema of the original shapes, so scalars stay 0-d.

    Parameters
    ----------
    model : Model, optional
        The PyMC model object. Unused; kept for call-site compatibility.
    idata : xr.DataTree
        The DataTree object returned by the sampling method.
    groups : Sequence[str]
        The ``idata`` groups to include in the dataset record. Defaults to the
        data groups; predictive groups such as ``prior_predictive`` or
        ``posterior_predictive`` can be added. Keep ``posterior`` out of the
        default use, since the digest would then fingerprint the fit instead
        of the data.

    """
    if isinstance(groups, str):
        groups = (groups,)
    if not any(group in idata and len(idata[group].data_vars) for group in groups):
        return

    mlflow.log_input(DataTreeDataset("inference_data", idata, groups), context="sample")


def log_model_graph(model: Model, path: str | Path) -> None:
    """Log the model graph PDF as artifact on MLflow.

    The graph is rendered in a temporary directory that is removed afterwards, also
    when rendering or the upload fails, so nothing is left in the working directory.

    Parameters
    ----------
    model : Model
        The PyMC model object.
    path : str | Path
        Name of the logged artifact without the ``.pdf`` extension, which Graphviz
        appends: ``"model_graph"`` is logged as ``model_graph.pdf``. Any directory
        part is ignored.

    Raises
    ------
    ValueError
        If ``path`` does not end in a file name.

    """
    name = _artifact_file_name(path)
    try:
        graph = pm.model_to_graphviz(model)
    except ImportError as e:
        msg = (
            "Unable to render the model graph. Please install the graphviz package. "
            f"{e}"
        )
        logger.info(msg)

        return None
    except Exception as e:
        msg = f"Unable to render the model graph. {e}"
        logger.info(msg)
        return None

    # `graph.render` writes the DOT source before it invokes `dot`, so a render
    # that raises would leave the source file behind. Rendering in a temporary
    # directory avoids that, for both the source and the PDF.
    with tempfile.TemporaryDirectory() as tmp_dir:
        try:
            saved_path = graph.render(Path(tmp_dir) / name)
        except Exception as e:
            msg = f"Unable to render the model graph. {e}"
            logger.info(msg)
            return None
        mlflow.log_artifact(saved_path)


def _get_random_variable_name(rv) -> str:
    op = rv.owner.op

    # `pymc.dims` builds a censored variable as `clip(rv, lower, upper)` rather
    # than as the `CensoredRV` `pm.Censored` gives, so the op carries no name to
    # report. This function only ever sees observed variables, where a clipped
    # RV is a censored likelihood.
    if getattr(op, "scalar_op", None) is ps.clip:
        return "Censored"

    # A `pymc.dims` variable wraps the real RV in a generic `XRV`, which would
    # otherwise be reported as "X". The distribution is on the wrapped op.
    op = getattr(op, "core_op", op)
    symbol = op.__class__.__name__

    if symbol.endswith("RV"):
        symbol = symbol[:-2]

    # pymc >= 6.5 names the `pymc.dims` censored op `DimCensoredRV`; earlier
    # releases build the censored likelihood as `clip`, caught above.
    if symbol == "DimCensored":
        return "Censored"

    return symbol


def log_types_of_parameters(model: Model) -> None:
    """Log the types of parameters in a PyMC model to MLflow.

    Parameters
    ----------
    model : Model
        The PyMC model object.

    """
    mlflow.log_param("n_free_RVs", len(model.free_RVs))
    mlflow.log_param("n_observed_RVs", len(model.observed_RVs))
    mlflow.log_param("n_deterministics", len(model.deterministics))
    mlflow.log_param("n_potentials", len(model.potentials))


def log_likelihood_type(model: Model) -> None:
    """Save the likelihood type of the model to MLflow.

    Parameters
    ----------
    model : Model
        The PyMC model object.

    """
    observed_RVs_types = [_get_random_variable_name(rv) for rv in model.observed_RVs]
    if len(observed_RVs_types) == 1:
        mlflow.log_param("likelihood", observed_RVs_types[0])
    elif len(observed_RVs_types) > 1:
        mlflow.log_param("observed_RVs_types", observed_RVs_types)


def log_model_derived_info(model: Model) -> None:
    """Log various model derived information to MLflow.

    Includes:

    - The types of parameters in the model.
    - The likelihood type of the model.
    - The model representation (str).
    - The model coordinates (coords.json).

    Parameters
    ----------
    model : Model
        The PyMC model object.

    """
    log_types_of_parameters(model)

    mlflow.log_text(model.str_repr(), "model_repr.txt")

    if model.coords:
        mlflow.log_dict(model.coords, "coords.json")

    log_model_graph(model, "model_graph")
    log_likelihood_type(model)


def log_sample_diagnostics(
    idata: xr.DataTree,
    tune: int | None = None,
) -> None:
    """Log sample diagnostics to MLflow.

    Includes:

    - The total number of divergences
    - The total sampling time in seconds (if available)
    - The time per draw in seconds (if available)
    - The number of tuning steps (if available)
    - The number of draws
    - The number of chains
    - The inference library used
    - The version of the inference library
    - The version of ArviZ

    Parameters
    ----------
    idata : xr.DataTree
        The DataTree object returned by the sampling method.
    tune : int, optional
        The number of tuning steps used in sampling. Derived from the
        inference data if not provided.

    """
    if "posterior" not in idata:
        raise KeyError("DataTree object does not contain the group posterior.")

    if "sample_stats" not in idata:
        raise KeyError("DataTree object does not contain the group sample_stats.")

    posterior = idata["posterior"]
    sample_stats = idata["sample_stats"]

    diverging = sample_stats["diverging"]

    chains = posterior.sizes["chain"]
    draws = posterior.sizes["draw"]
    posterior_samples = chains * draws

    # External NUTS samplers stamp these on `posterior` rather than
    # `sample_stats` (see `pymc.backends.arviz.patch_nutpie_idata`), so look in
    # both before falling back to the caller-supplied `tune`.
    attrs = {**posterior.attrs, **sample_stats.attrs}
    tuning_step = attrs.get("tuning_steps", tune)
    if tuning_step is not None:
        tuning_samples = tuning_step * chains
        mlflow.log_param("tuning_steps", tuning_step)
        mlflow.log_param("tuning_samples", tuning_samples)

    total_divergences = diverging.sum().item()
    mlflow.log_metric("total_divergences", total_divergences)
    if sampling_time := attrs.get("sampling_time"):
        mlflow.log_metric("sampling_time", sampling_time)
        mlflow.log_metric(
            "time_per_draw",
            sampling_time / posterior_samples,
        )

    mlflow.log_param("draws", draws)
    mlflow.log_param("chains", chains)
    mlflow.log_param("posterior_samples", posterior_samples)

    if inference_library := posterior.attrs.get("inference_library"):
        mlflow.log_param("inference_library", inference_library)
        mlflow.log_param(
            "inference_library_version",
            posterior.attrs["inference_library_version"],
        )


def log_elbo_history(approx: Any) -> None:
    """Log the ELBO history of a fitted variational approximation to MLflow.

    ``Approximation.hist`` records the loss (the negative ELBO) at each
    fitting iteration of ``pm.fit``. The values are sign-flipped here, so
    the logged ``elbo`` metric follows the convention that higher is
    better, and are logged as step metrics so the optimization progress
    is visible in the MLflow UI. The first and best values are also
    logged as the ``final_elbo`` and ``max_elbo`` params.

    Nothing is logged when the approximation does not expose a history.

    Parameters
    ----------
    approx : Approximation
        The approximation returned by ``pm.fit``.

    """
    hist = getattr(approx, "hist", None)
    if hist is None:
        return

    elbo = [-float(value) for value in np.asarray(hist).ravel()]
    if not elbo:
        return

    # One batched call: a long fit records one metric per iteration, so
    # the per-step loop would issue thousands of requests.
    timestamp = int(time.time() * 1000)
    metrics = [
        Metric("elbo", value, timestamp, step) for step, value in enumerate(elbo)
    ]
    MlflowClient().log_batch(mlflow.active_run().info.run_id, metrics)

    mlflow.log_param("final_elbo", elbo[-1])
    mlflow.log_param("max_elbo", max(elbo))


def log_approximation_info(approx: Any) -> None:
    """Log information about a fitted variational approximation to MLflow.

    Logs the name of the approximation class (``MeanField``, ``FullRank``,
    ...) and the number of variational parameters the approximation fits,
    so runs of different approximation families are comparable.

    Parameters
    ----------
    approx : Approximation
        The approximation returned by ``pm.fit``.

    """
    mlflow.log_param("approximation_class", type(approx).__name__)
    mlflow.log_param("n_free_params", int(approx.ndim))


def _optimizer_scalar(dataset: xr.Dataset, field: str) -> str | None:
    """Render a scalar entry of the ``optimizer_result`` group for a param.

    Array-valued entries (the solution vector, the Jacobian, ...) are
    skipped: they are logged as artifacts with the inference data.

    """
    array = dataset[field]
    if array.ndim != 0:
        return None
    value = array.item()
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode()
    return str(value)


def _optimizer_group(idata: xr.DataTree) -> xr.Dataset | None:
    """Return the ``optimizer_result`` dataset of an approximate fit.

    ``None`` when the inference data does not carry the group, so callers
    skip the optimizer logging instead of failing a finished fit.

    """
    if "optimizer_result" not in idata:
        return None
    return idata["optimizer_result"].dataset


def log_optimizer_result(idata: xr.DataTree) -> None:
    """Log the result of the optimizer behind an approximate fit to MLflow.

    The pymc-extras approximate fitters (``fit_dadvi``, ``fit_laplace``,
    ``fit_pathfinder``) attach an ``optimizer_result`` group to the
    inference data they return, built from the SciPy
    :class:`~scipy.optimize.OptimizeResult`. This function logs the
    objective value, the iteration and function-evaluation counts, the
    success flag and the message from that group as MLflow params.

    Nothing is logged when the group or a field is missing, so a fitter
    that reports less never fails a finished run.

    Parameters
    ----------
    idata : xr.DataTree
        The DataTree object returned by the fitter.

    """
    dataset = _optimizer_group(idata)
    if dataset is None:
        return

    fields = {
        "fun": "optimizer_objective",
        "nit": "optimizer_iterations",
        "nfev": "optimizer_function_evaluations",
        "success": "optimizer_success",
        "message": "optimizer_message",
    }
    params = {
        param: value
        for field, param in fields.items()
        if field in dataset and (value := _optimizer_scalar(dataset, field)) is not None
    }
    if params:
        mlflow.log_params(params)


def log_approximate_diagnostics(idata: xr.DataTree) -> None:
    """Log optimizer-based diagnostics of an approximate fit to MLflow.

    Supplements :func:`log_optimizer_result` with the fields only some
    SciPy methods report: the gradient-evaluation count, the status code
    and the optimization method. Nothing is logged when the
    ``optimizer_result`` group or a field is missing.

    Parameters
    ----------
    idata : xr.DataTree
        The DataTree object returned by the fitter.

    """
    dataset = _optimizer_group(idata)
    if dataset is None:
        return

    fields = {
        "njev": "optimizer_gradient_evaluations",
        "status": "optimizer_status",
        "method": "optimizer_method",
    }
    params = {
        param: value
        for field, param in fields.items()
        if field in dataset and (value := _optimizer_scalar(dataset, field)) is not None
    }
    if params:
        mlflow.log_params(params)


def log_inference_data(
    idata: xr.DataTree,
    save_file: str | Path = "idata.nc",
) -> None:
    """Log the DataTree to MLflow as netCDF or Zarr.

    The data is written to a temporary directory inside the parent of
    ``save_file`` and removed after upload. If the removal fails, for example
    because another process still holds a file open on Windows, the directory
    is left behind rather than failing a fit whose artifact is already logged.

    Parameters
    ----------
    idata : xr.DataTree
        The DataTree object returned by the sampling method.
    save_file : str or Path
        Path whose file name becomes the artifact name and whose suffix picks
        the format (``.zarr`` for a Zarr directory store, anything else for
        netCDF). Its parent directory must exist.

    Raises
    ------
    FileNotFoundError
        If the parent directory of ``save_file`` does not exist.

    """
    save_file = Path(save_file)
    if not save_file.parent.is_dir():
        raise FileNotFoundError(f"Parent directory of {save_file} does not exist.")
    with tempfile.TemporaryDirectory(
        dir=save_file.parent,
        prefix=".mlflow_pymc_idata_",
        ignore_cleanup_errors=True,
    ) as tmp:
        local = save_idata(idata, Path(tmp) / save_file.name)
        # log_artifact uploads a directory recursively (mlflow >= 2.0).
        mlflow.log_artifact(str(local))


def log_versions() -> None:
    """Log the versions of PyMC, PyTensor, ArviZ, xarray, MLflow and the idata
    backends to MLflow.

    The backends are the packages xarray can write inference data with:
    ``zarr``, ``netCDF4`` and ``h5netcdf``. A backend that is not installed is
    skipped, so ``zarr_version``, ``netcdf4_version`` and ``h5netcdf_version``
    are logged only when present. Versions come from package metadata, so no
    backend is imported.

    The pytensor version is tagged because the compiled graph is what the run
    actually executed.
    """
    mlflow.log_param("mlflow_version", mlflow.__version__)
    mlflow.log_param("pymc_version", pm.__version__)
    mlflow.log_param("pytensor_version", metadata.version("pytensor"))
    mlflow.log_param("arviz_version", az.__version__)
    mlflow.log_param("xarray_version", xr.__version__)
    for package in _IDATA_BACKENDS:
        try:
            package_version = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
        mlflow.log_param(f"{package.lower()}_version", package_version)
