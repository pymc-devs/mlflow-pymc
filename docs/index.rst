mlflow-pymc
***********

MLflow autologging for PyMC models. ``mlflow_pymc`` turns MLflow
tracking on for ``pm.sample`` and ``pm.find_MAP`` with a single call to
:func:`~mlflow_pymc.autolog`: versions, model structure, diagnostics,
summaries, and the inference data land in the active run without custom
logging code.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   user_guide/compute_environment
   api_reference
