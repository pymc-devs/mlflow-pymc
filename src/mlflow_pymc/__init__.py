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
"""MLflow logging utilities for PyMC models."""

from mlflow_pymc.autolog import autolog, log_error
from mlflow_pymc.callbacks import create_log_callback, create_nutpie_log_callback
from mlflow_pymc.idata import load_idata, save_idata
from mlflow_pymc.logging import (
    DataTreeDataset,
    log_approximate_diagnostics,
    log_approximation_info,
    log_arviz_summary,
    log_convergence_metrics,
    log_elbo_history,
    log_inference_data,
    log_likelihood_type,
    log_metadata,
    log_model_derived_info,
    log_model_graph,
    log_optimizer_result,
    log_sample_diagnostics,
    log_types_of_parameters,
    log_versions,
)

__version__ = "0.0.1"

__all__ = [
    "DataTreeDataset",
    "autolog",
    "create_log_callback",
    "create_nutpie_log_callback",
    "load_idata",
    "log_approximate_diagnostics",
    "log_approximation_info",
    "log_arviz_summary",
    "log_elbo_history",
    "log_convergence_metrics",
    "log_error",
    "log_inference_data",
    "log_likelihood_type",
    "log_metadata",
    "log_model_derived_info",
    "log_model_graph",
    "log_optimizer_result",
    "log_sample_diagnostics",
    "log_types_of_parameters",
    "log_versions",
    "save_idata",
]
