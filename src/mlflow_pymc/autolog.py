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
"""Autologging for PyMC sampling.

Calling :func:`autolog` patches ``pm.sample``, ``pm.fit``, ``pm.find_MAP`` and
the predictive samplers so every subsequent call logs to the active MLflow run
without custom logging code.

With ``pm.sample`` patched, each call logs:

- :func:`~mlflow_pymc.log_versions`: versions of PyMC, PyTensor, ArviZ, xarray,
  MLflow and the idata backends.
- An ``inference_type`` tag, ``"mcmc"``, so runs of different kinds are
  distinguishable in the MLflow UI.
- :func:`~mlflow_pymc.log_model_derived_info`: types of parameters, coords,
  model graph, etc.
- The effective ``nuts_sampler`` (from the returned idata), plus the requested
  one as ``requested_nuts_sampler`` when the two differ.
- :func:`~mlflow_pymc.log_sample_diagnostics`: divergences, sampling time, etc.
- :func:`~mlflow_pymc.log_arviz_summary`: summary statistics, plus the run-level
  convergence metrics (``rhat_max``, ``ess_bulk_min``, ``ess_tail_min``) it logs
  alongside the artifact.
- :func:`~mlflow_pymc.log_metadata`: the data used in the model.
- The inference data as an artifact, stamped with
  ``idata.attrs["mlflow_run_id"]``.
- On failure, the traceback as an artifact before the error is re-raised, so
  failed runs stay inspectable.

A ``pm.sample`` result that is not a ``DataTree`` (``return_inferencedata=False``
returns a ``MultiTrace``) is returned unchanged: the model-level logging above
still happens, but no DataTree-specific logging (run stamp, diagnostics,
inference-data artifact) runs for it.

With ``pm.fit`` patched, each call logs:

- :func:`~mlflow_pymc.log_versions`: versions of PyMC, PyTensor, ArviZ, xarray,
  MLflow and the idata backends.
- An ``inference_type`` tag, ``"variational"``, so runs of different kinds are
  distinguishable in the MLflow UI.
- :func:`~mlflow_pymc.log_model_derived_info`: types of parameters, coords,
  model graph, etc.
- :func:`~mlflow_pymc.log_approximation_info`: approximation class and the
  number of variational parameters it fits.
- :func:`~mlflow_pymc.log_elbo_history`: the ELBO history as step metrics
  (sign-flipped from ``Approximation.hist`` so higher is better), plus the
  ``final_elbo`` and ``max_elbo`` params.
- With the default ``vi_draws=500``, the draws sampled from the fitted
  approximation: the ArviZ summary, the data used in the model, and the
  inference data as an artifact, like a ``pm.sample`` run. ``vi_draws=0``
  skips the extra sampling pass.
- On failure, the traceback as an artifact before the error is re-raised.

With the pymc-extras approximate fitters patched (``fit_dadvi``,
``fit_laplace``, ``fit_pathfinder``, silently skipped when pymc-extras is
not installed), each call logs:

- :func:`~mlflow_pymc.log_versions`: versions of PyMC, PyTensor, ArviZ, xarray,
  MLflow and the idata backends.
- An ``inference_type`` tag, ``"approximate"``, plus the ``fitter`` param, so
  runs of different kinds and fitters are distinguishable in the MLflow UI.
- :func:`~mlflow_pymc.log_model_derived_info`: types of parameters, coords,
  model graph, etc.
- The shape of the posterior the fitter produced (``posterior_chains``,
  ``posterior_draws``, ``posterior_samples``).
- :func:`~mlflow_pymc.log_optimizer_result`: the SciPy objective,
  iterations, evaluations, success flag and message behind the fit.
- :func:`~mlflow_pymc.log_approximate_diagnostics`: the optimizer fields
  only some SciPy methods report (gradient evaluations, status, method).
- The ArviZ summary, the data used in the model, and the inference data as
  an artifact, like a ``pm.sample`` run, stamped with ``idata.attrs
  ["mlflow_run_id"]``. A result that is not a ``DataTree`` is returned
  without logging anything.
- On failure, the traceback as an artifact before the error is re-raised.

The patches reach the fitters through ``pymc_extras`` attribute access
(``pymc_extras.fit_dadvi(...)``, ``pymc_extras.inference.fit_dadvi(...)
after ``autolog()``); a ``from pymc_extras import fit_dadvi`` binding made
before ``autolog()`` holds the unpatched callable.

With ``pm.find_MAP`` patched, each call logs
:func:`~mlflow_pymc.log_model_derived_info`.

With ``pm.sample_prior_predictive`` and ``pm.sample_posterior_predictive``
patched, each call logs the predictive draws as an artifact, so they sit in
the run next to the main trace: ``prior_predictive.nc`` holding only the
``prior`` and ``prior_predictive`` groups, and ``posterior_predictive.nc``
holding only the ``posterior_predictive`` group. Both are stamped with
``attrs["mlflow_run_id"]`` like the main trace, and both follow the
``idata_format`` of the ``pm.sample`` patch. A call with
``predictions=True`` logs its out-of-sample draws to a separate
``predictions.nc`` so in-sample checks and out-of-sample predictions can
coexist in the same run. When no MLflow run is active, a predictive call
starts one so the stamp and the artifact share it. A result that is not a
``DataTree`` is returned without logging anything.

Live tracking during sampling is opt-in: pass
``callback=mlflow_pymc.create_log_callback(...)`` to ``pm.sample`` (or
``progress_callback=mlflow_pymc.create_nutpie_log_callback(...)`` to
``nutpie.sample``) alongside autologging. Autolog does not attach a callback
itself: on pymc 6, giving ``pm.sample`` any callback switches the sampler from
nutpie to the built-in one, so attaching one by default would silently change
what runs.

Examples
--------
.. code-block:: python

    import mlflow

    import pymc as pm

    import mlflow_pymc

    mlflow_pymc.autolog()

    # Usual PyMC model code
    with pm.Model() as model:
        mu = pm.Normal("mu", mu=0, sigma=1)
        obs = pm.Normal("obs", mu=mu, sigma=1, observed=[1, 2, 3])

    # Incorporate into MLflow workflow
    mlflow.set_experiment("PyMC Experiment")

    with mlflow.start_run():
        idata = pm.sample(model=model)

"""

import inspect
import sys
import tempfile
import traceback
import weakref
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any

import pymc as pm
import xarray as xr

try:
    import mlflow
except ImportError:  # pragma: no cover
    msg = "This module requires mlflow. Install using `pip install mlflow`"
    raise ImportError(msg)

from mlflow.utils.autologging_utils import (
    autologging_integration,
    autologging_is_disabled,
)

from mlflow_pymc.idata import IdataFormat, _select_groups, require_zarr
from mlflow_pymc.logging import (
    log_approximate_diagnostics,
    log_approximation_info,
    log_arviz_summary,
    log_elbo_history,
    log_inference_data,
    log_metadata,
    log_model_derived_info,
    log_optimizer_result,
    log_sample_diagnostics,
    log_versions,
)

FLAVOR_NAME = "pymc"

# The pymc-extras approximate fitters autolog patches, resolved lazily so the
# package stays optional. Known upstream gap: fit_pathfinder currently raises
# "functools.partial() got multiple values for keyword argument 'callback'"
# (pymc-extras); the patch is wired and tested at the stub level, with an
# end-to-end test to follow once upstream is fixed.
_APPROXIMATE_FITTERS = ("fit_dadvi", "fit_laplace", "fit_pathfinder")

# Wrappers installed by autolog, so a later call can strip them and leave
# other wrappers alone.
_AUTOLOG_WRAPPERS: weakref.WeakSet[Callable] = weakref.WeakSet()


def log_error(func: Callable, file_name: str) -> Callable:
    """Log a caught error and traceback to MLflow, then re-raise.

    .. note::

        The error is still raised to the program; it is just logged to MLflow.

    Parameters
    ----------
    func : Callable
        Arbitrary function.
    file_name : str
        The name of the MLflow artifact.

    Examples
    --------

    .. code-block:: python

        import mlflow

        from mlflow_pymc import log_error


        def raising_function():
            raise NotImplementedError("Sorry. Not implemented")


        func = log_error(raising_function, file_name="raising-function")

        with mlflow.start_run():
            func()

    """

    @wraps(func)
    def wrapped(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception:
            with tempfile.TemporaryDirectory() as tmp_dir:
                path = Path(tmp_dir) / file_name
                with path.open("w") as f:
                    traceback.print_exc(file=f)

                mlflow.log_artifact(str(path))
            raise

    return wrapped


def _autolog_wrapper(wrapper: Callable) -> Callable:
    """Register ``wrapper`` as one that ``autolog`` installed."""
    _AUTOLOG_WRAPPERS.add(wrapper)
    return wrapper


def _without_autolog_wrappers(func: Callable) -> Callable:
    """Strip the wrappers ``autolog`` installed on ``func``.

    Wrappers installed by other code stay in place.

    """
    return inspect.unwrap(func, stop=lambda f: f not in _AUTOLOG_WRAPPERS)


def _idata_artifact_name(idata_format: IdataFormat | str) -> str:
    """Artifact name under which ``autolog`` stores the inference data."""
    return f"idata{IdataFormat(idata_format).suffix}"


def _predictive_artifact_name(kind: str, idata_format: IdataFormat | str) -> str:
    """Artifact name under which ``autolog`` stores a predictive result."""
    return f"{kind}{IdataFormat(idata_format).suffix}"


def _log_predictive(result: Any, artifact: str, groups: list[str]) -> None:
    """Log a predictive result as an artifact holding only ``groups``.

    No-op when the result is not a ``DataTree``, so callables that do not
    follow the current PyMC return type are left alone.
    """
    if not isinstance(result, xr.DataTree):
        return
    if mlflow.active_run() is None:
        # mlflow's fluent logging starts an implicit run for the artifact
        # itself, but that happens after the stamp: start ours so the stamp
        # and the artifact land in the same run.
        mlflow.start_run()
    _attach_run_id(result)
    log_inference_data(_select_groups(result, groups), save_file=artifact)


def _check_idata_format(idata_format: IdataFormat | str, *, preflight: bool) -> None:
    """Reject an unknown format; with ``preflight``, prove the Zarr writer works."""
    try:
        fmt = IdataFormat(idata_format)
    except ValueError:
        allowed = [member.value for member in IdataFormat]
        raise ValueError(
            f"idata_format must be one of {allowed}, got {idata_format!r}."
        ) from None
    if preflight and fmt is IdataFormat.ZARR:
        require_zarr(writing=True)


def _check_arguments_first(autolog_fn: Callable) -> Callable:
    """Run the checks before mlflow stores the call as the integration's config.

    mlflow records every call, ``disable=False`` included, before the body runs,
    so an error raised inside the body would re-enable patches that an earlier
    ``autolog(disable=True)`` switched off.
    """
    signature = inspect.signature(autolog_fn)

    @wraps(autolog_fn)
    def checked(*args: Any, **kwargs: Any) -> None:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        _check_idata_format(
            bound.arguments["idata_format"], preflight=not bound.arguments["disable"]
        )
        vi_draws = bound.arguments["vi_draws"]
        if not isinstance(vi_draws, int) or isinstance(vi_draws, bool) or vi_draws < 0:
            raise ValueError(
                f"vi_draws must be a non-negative integer, got {vi_draws!r}."
            )
        autolog_fn(*args, **kwargs)

    return checked


def _attach_run_id(idata: xr.DataTree) -> None:
    """Stamp the active MLflow run id onto ``idata.attrs``.

    No-op when no MLflow run is active.

    Parameters
    ----------
    idata : xr.DataTree
        The DataTree object to stamp.
    """
    run = mlflow.active_run()
    if run is None:
        return
    idata.attrs["mlflow_run_id"] = run.info.run_id


def _effective_nuts_sampler(idata: xr.DataTree, requested: str | None) -> str:
    """Return the sampler that actually ran.

    External and built-in samplers alike stamp ``inference_library`` on the
    ``posterior`` group (see ``pymc.backends.arviz``), so that is the
    authoritative answer. DataTree results without the attribute, such as the
    mock sampler used for testing, fall back to the requested sampler, and to
    ``"unknown"`` when nothing was requested either.
    """
    if "posterior" in idata.children:
        inference_library = idata["posterior"].attrs.get("inference_library")
        if isinstance(inference_library, str) and inference_library:
            return inference_library
    return requested if requested is not None else "unknown"


def _log_nuts_sampler(idata: xr.DataTree, requested: str | None) -> None:
    """Log the effective ``nuts_sampler`` and, on a mismatch, the requested one."""
    effective = _effective_nuts_sampler(idata, requested)
    mlflow.log_param("nuts_sampler", effective)
    if requested is not None and effective != requested:
        mlflow.log_param("requested_nuts_sampler", requested)


def _log_approximate_posterior_info(idata: xr.DataTree) -> None:
    """Log the shape of the posterior an approximate fitter produced.

    No-op when the result does not carry a posterior group, so a fitter
    that returns something else is left alone.

    """
    if "posterior" not in idata:
        return
    posterior = idata["posterior"]
    chains = posterior.sizes.get("chain", 1)
    draws = posterior.sizes.get("draw", 1)
    mlflow.log_param("posterior_chains", chains)
    mlflow.log_param("posterior_draws", draws)
    mlflow.log_param("posterior_samples", chains * draws)


@_check_arguments_first
@autologging_integration(FLAVOR_NAME)
def autolog(
    log_sampler_info: bool = True,
    log_metadata_info: bool = True,
    log_model_info: bool = True,
    sample_error_file: str | None = "sample-error.txt",
    summary_var_names: list[str] | None = None,
    arviz_summary_kwargs: dict | None = None,
    vi_draws: int = 500,
    idata_format: IdataFormat | str = IdataFormat.NETCDF,
    disable: bool = False,
    silent: bool = False,
) -> None:
    """Autologging support for PyMC models.

    Includes logging of sampler diagnostics, model information, data used in the
    model, and the inference data upon sampling with ``pm.sample``, the ELBO
    history and posterior draws of the approximation upon fitting with
    ``pm.fit``, and the predictive draws upon calls to
    ``pm.sample_prior_predictive`` and ``pm.sample_posterior_predictive``. A
    ``pm.sample`` result that is not a ``DataTree``, such as the ``MultiTrace``
    returned with ``return_inferencedata=False``, is returned without
    DataTree-specific logging.

    For more information about MLflow, see
    https://mlflow.org/docs/latest/python_api/mlflow.html

    Parameters
    ----------
    log_sampler_info : bool, optional
        Whether to log sampler diagnostics and the ArviZ summary. Default is True.
    log_metadata_info : bool, optional
        Whether to log the metadata of inputs used in the model. Default is True.
    log_model_info : bool, optional
        Whether to log model information. Default is True.
    sample_error_file : str, optional
        The name of the file to log the error if an error occurs during sampling. If
        None, the error will not be logged. Default is "sample-error.txt".
    summary_var_names : list[str], optional
        The names of the variables to include in the ArviZ summary. Default is
        all the variables in the DataTree object.
    arviz_summary_kwargs : dict, optional
        Additional keyword arguments to pass to `az.summary`. Pass
        ``convergence_metrics=False`` here to skip the run-level convergence
        metrics (``rhat_max``, ``ess_bulk_min``, ``ess_tail_min``) logged
        alongside the summary by default.
    vi_draws : int, optional
        Number of draws to sample from the approximation returned by
        ``pm.fit``, so a variational run leaves a posterior comparable to
        a ``pm.sample`` run. Default is 500. ``0`` skips the extra
        sampling pass; the ELBO history is logged either way.
    idata_format : {"netcdf", "zarr"}, optional
        Format of the inference-data artifact logged by the ``pm.sample`` patch:
        ``"netcdf"`` writes ``idata.nc``, ``"zarr"`` writes the directory
        ``idata.zarr``. Default is ``"netcdf"``.
    disable : bool, optional
        Whether to disable autologging. Default is False.
    silent : bool, optional
        Whether to suppress all warnings. Default is False.

    Notes
    -----
    ``idata_format="zarr"`` requires the ``zarr`` extra:
    ``pip install 'mlflow-pymc[zarr]'``. A Zarr store is a directory with
    several files per variable, so remote artifact stores pay per file on
    upload and download, whereas netCDF is a single file.

    Calling ``autolog`` again replaces its earlier patches instead of stacking
    them, so the last call decides what is logged, and ``autolog(disable=True)``
    switches the patches off until the next call. A wrapper that other code
    installs on top of an ``autolog`` patch is left in place together with the
    patch beneath it, so a later ``autolog`` call adds a second patch above it
    and each sample is logged twice. The argument checks run before mlflow
    records the call, so a rejected call leaves the previous state in place,
    including ``disable=True``.

    When pymc-extras is installed, the approximate fitters (``fit_dadvi``,
    ``fit_laplace``, ``fit_pathfinder``) are patched too; without it, they
    are silently skipped and the pymc-extras dependency stays optional.

    Autologging logs to the active MLflow run; with none active, mlflow's
    fluent logging starts one implicitly, as with its other autolog flavors,
    so wrap the sampling call in ``mlflow.start_run()`` when the run should
    be yours. Live tracking during
    sampling stays opt-in through ``create_log_callback`` and
    ``create_nutpie_log_callback``: autolog attaches no callback, because on
    pymc 6 any callback passed to ``pm.sample`` switches the sampler from
    nutpie to the built-in one.

    Raises
    ------
    ValueError
        If ``idata_format`` is not ``"netcdf"`` or ``"zarr"``, or if
        ``vi_draws`` is not a non-negative integer.
    ImportError
        If ``idata_format="zarr"`` and ``zarr`` is missing or xarray is older
        than the floor of the ``zarr`` extra.

    Examples
    --------
    Autologging for a PyMC model:

    .. code-block:: python

        import mlflow

        import pymc as pm

        import mlflow_pymc

        mlflow_pymc.autolog()

        # Usual PyMC model code
        with pm.Model() as model:
            mu = pm.Normal("mu", mu=0, sigma=1)
            obs = pm.Normal("obs", mu=mu, sigma=1, observed=[1, 2, 3])

        # Incorporate into MLflow workflow
        mlflow.set_experiment("PyMC Experiment")

        with mlflow.start_run():
            idata = pm.sample(model=model)

    """
    idata_artifact = _idata_artifact_name(idata_format)
    arviz_summary_kwargs = arviz_summary_kwargs or {}

    def patch_sample(sample: Callable) -> Callable:
        @wraps(sample)
        def new_sample(*args, **kwargs):
            log_versions()

            model = pm.modelcontext(kwargs.get("model"))
            requested_nuts_sampler = kwargs.get("nuts_sampler")

            mlflow.set_tag("inference_type", "mcmc")

            if log_model_info:
                log_model_derived_info(model)

            idata = sample(*args, **kwargs)
            if not isinstance(idata, xr.DataTree):
                # Non-DataTree results (MultiTrace with
                # ``return_inferencedata=False``) have nothing to stamp or
                # serialize; return them without DataTree-specific logging.
                return idata
            _attach_run_id(idata)
            _log_nuts_sampler(idata, requested_nuts_sampler)

            # Align with the default values in pymc.sample
            tune = kwargs.get("tune", 1000)

            if log_sampler_info:
                log_sample_diagnostics(idata, tune=tune)
                log_arviz_summary(
                    idata,
                    "summary.html",
                    var_names=summary_var_names,
                    **arviz_summary_kwargs,
                )

            if log_metadata_info:
                log_metadata(model=model, idata=idata)

            log_inference_data(idata, save_file=idata_artifact)

            return idata

        logged: Callable = new_sample
        if sample_error_file:
            logged = log_error(logged, sample_error_file)

        @wraps(sample)
        def dispatch(*args, **kwargs):
            # Outermost layer, so a disabled integration skips error logging too.
            if autologging_is_disabled(FLAVOR_NAME):
                return sample(*args, **kwargs)
            return logged(*args, **kwargs)

        return _autolog_wrapper(dispatch)

    pm.sample = patch_sample(_without_autolog_wrappers(pm.sample))

    def patch_fit(fit: Callable) -> Callable:
        @wraps(fit)
        def new_fit(*args, **kwargs):
            log_versions()

            model_arg = kwargs.get("model")
            if model_arg is None and args:
                # ``pm.fit`` accepts its keyword arguments positionally.
                bound = inspect.signature(fit).bind(*args, **kwargs)
                bound.apply_defaults()
                model_arg = bound.arguments.get("model")
            model = pm.modelcontext(model_arg)

            mlflow.set_tag("inference_type", "variational")

            if log_model_info:
                log_model_derived_info(model)

            approx = fit(*args, **kwargs)

            log_approximation_info(approx)

            if log_sampler_info:
                log_elbo_history(approx)

            if vi_draws:
                idata = approx.sample(draws=vi_draws)
                _attach_run_id(idata)

                if log_sampler_info:
                    log_arviz_summary(
                        idata,
                        "summary.html",
                        var_names=summary_var_names,
                        **arviz_summary_kwargs,
                    )

                if log_metadata_info:
                    log_metadata(model=model, idata=idata)

                log_inference_data(idata, save_file=idata_artifact)

            return approx

        logged: Callable = new_fit
        if sample_error_file:
            logged = log_error(logged, sample_error_file)

        @wraps(fit)
        def dispatch(*args, **kwargs):
            # Outermost layer, so a disabled integration skips error logging too.
            if autologging_is_disabled(FLAVOR_NAME):
                return fit(*args, **kwargs)
            return logged(*args, **kwargs)

        return _autolog_wrapper(dispatch)

    pm.fit = patch_fit(_without_autolog_wrappers(pm.fit))

    def patch_find_MAP(find_MAP):
        @wraps(find_MAP)
        def new_find_MAP(*args, **kwargs):
            if autologging_is_disabled(FLAVOR_NAME):
                return find_MAP(*args, **kwargs)
            model = pm.modelcontext(kwargs.get("model"))

            if log_model_info:
                log_model_derived_info(model)

            return find_MAP(*args, **kwargs)

        return _autolog_wrapper(new_find_MAP)

    pm.find_MAP = patch_find_MAP(_without_autolog_wrappers(pm.find_MAP))

    def patch_predictive(
        predictive: Callable,
        artifact: str,
        groups: list[str],
        predictions_artifact: str | None = None,
    ) -> Callable:
        @wraps(predictive)
        def dispatch(*args, **kwargs):
            # Outermost layer, so a disabled integration skips logging too.
            if autologging_is_disabled(FLAVOR_NAME):
                return predictive(*args, **kwargs)

            result = predictive(*args, **kwargs)
            if (
                predictions_artifact is not None
                and isinstance(result, xr.DataTree)
                and "predictions" in result.children
            ):
                # ``predictions=True`` stores out-of-sample draws in the
                # ``predictions`` group: give them their own artifact so
                # in-sample checks and out-of-sample predictions can
                # coexist in the same run.
                _log_predictive(result, predictions_artifact, ["predictions"])
            else:
                _log_predictive(result, artifact, groups)
            return result

        return _autolog_wrapper(dispatch)

    pm.sample_prior_predictive = patch_predictive(
        _without_autolog_wrappers(pm.sample_prior_predictive),
        artifact=_predictive_artifact_name("prior_predictive", idata_format),
        groups=["prior", "prior_predictive"],
    )
    pm.sample_posterior_predictive = patch_predictive(
        _without_autolog_wrappers(pm.sample_posterior_predictive),
        artifact=_predictive_artifact_name("posterior_predictive", idata_format),
        groups=["posterior_predictive"],
        predictions_artifact=_predictive_artifact_name("predictions", idata_format),
    )

    def patch_fitter(fitter: Callable, name: str) -> Callable:
        @wraps(fitter)
        def new_fitter(*args, **kwargs):
            log_versions()

            model_arg = kwargs.get("model")
            if model_arg is None and args:
                # ``fit_dadvi`` and ``fit_pathfinder`` accept their keyword
                # arguments positionally: bind against the fitter signature
                # so a positional call works outside a model context too.
                bound = inspect.signature(fitter).bind(*args, **kwargs)
                bound.apply_defaults()
                model_arg = bound.arguments.get("model")
            model = pm.modelcontext(model_arg)

            mlflow.set_tag("inference_type", "approximate")

            if log_model_info:
                log_model_derived_info(model)

            idata = fitter(*args, **kwargs)
            if not isinstance(idata, xr.DataTree):
                return idata
            _attach_run_id(idata)

            mlflow.log_param("fitter", name)
            _log_approximate_posterior_info(idata)
            log_optimizer_result(idata)
            log_approximate_diagnostics(idata)

            if log_sampler_info:
                log_arviz_summary(
                    idata,
                    "summary.html",
                    var_names=summary_var_names,
                    **arviz_summary_kwargs,
                )

            if log_metadata_info:
                log_metadata(model=model, idata=idata)

            log_inference_data(idata, save_file=idata_artifact)

            return idata

        logged: Callable = new_fitter
        if sample_error_file:
            logged = log_error(logged, sample_error_file)

        @wraps(fitter)
        def dispatch(*args, **kwargs):
            # Outermost layer, so a disabled integration skips error logging too.
            if autologging_is_disabled(FLAVOR_NAME):
                return fitter(*args, **kwargs)
            return logged(*args, **kwargs)

        return _autolog_wrapper(dispatch)

    def patch_pymc_extras() -> None:
        """Patch the pymc-extras approximate fitters when the package is there.

        The import is resolved lazily, so pymc-extras stays an optional
        dependency: without it, autolog applies the pymc patches and
        silently skips the fitters. A call installed earlier wrappers by
        the same route, so a second ``autolog()`` replaces rather than
        stacks them, like the pymc patches.

        """
        try:
            import pymc_extras
        except ImportError:  # pragma: no cover - depends on the environment
            return

        inference = getattr(pymc_extras, "inference", None)
        if inference is None:
            return

        for name in _APPROXIMATE_FITTERS:
            original = getattr(inference, name, None)
            if original is None:
                continue
            wrapper = patch_fitter(_without_autolog_wrappers(original), name)
            setattr(inference, name, wrapper)
            if hasattr(pymc_extras, name):
                setattr(pymc_extras, name, wrapper)
            # ``pmx.fit`` imports ``fit_laplace`` and ``fit_pathfinder`` from
            # the subpackages they are defined in, so patch that module too
            # or those routes bypass autologging entirely.
            home = getattr(original, "__module__", None)
            if home and home.startswith("pymc_extras."):
                module = sys.modules.get(home)
                if module is not None and getattr(module, name, None) is original:
                    setattr(module, name, wrapper)

    patch_pymc_extras()
