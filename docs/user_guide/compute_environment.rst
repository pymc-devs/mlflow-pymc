Track your compute environment
******************************

Run comparisons in MLflow are only fair when the runs come from
comparable machines: time per draw from a 64-core server and a laptop
are not the same number. This guide shows how to attach compute
environment context to PyMC runs with tools you already have. There is
no wrapper for this in ``mlflow_pymc``, and none is needed; MLflow
system metrics and standard libraries do the work once you know how to
combine them.

System metrics: CPU, GPU, memory, disk, network over the run
============================================================

MLflow can log resource usage over the course of a run as system
metrics. Enable it once per process, or per run::

    import mlflow

    mlflow.enable_system_metrics_logging()
    # or: mlflow.start_run(log_system_metrics=True)

This needs ``psutil`` installed, plus ``nvidia-ml-py`` for GPU metrics.
See the `MLflow system metrics guide
<https://mlflow.org/docs/latest/ml/tracking/system-metrics/>`_ for the
full metric list and the sampling-interval options.

Hardware identity: which machine produced the run
=================================================

System metrics cover utilization, but they never record *which*
machine produced the run. Log a few identity tags as well. The
following snippet is copy-paste; put it next to the sampling call::

    import platform

    import mlflow
    import psutil

    # Open the run explicitly and put the sampling call in the same
    # context; otherwise set_tags would create an implicit run that the
    # sampling call may not reuse.
    with mlflow.start_run():
        tags = {
            "cpu_model": platform.processor(),
            "cpu_cores_physical": str(psutil.cpu_count(logical=False)),
            "cpu_cores_logical": str(psutil.cpu_count(logical=True)),
            "total_ram_gb": str(round(psutil.virtual_memory().total / 1e9, 1)),
        }

        # GPU identity is optional: only attempt it when an NVIDIA GPU and
        # pynvml are present.
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            gpu_name = name.decode() if isinstance(name, bytes) else name
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            driver = pynvml.nvmlSystemGetDriverVersion()
            driver = driver.decode() if isinstance(driver, bytes) else driver
            tags.update(
                {
                    "gpu_model": gpu_name,
                    "gpu_total_memory_gb": str(round(memory.total / 1e9, 1)),
                    "nvidia_driver": driver,
                }
            )
        except Exception:  # noqa: BLE001, S110 -- any GPU introspection miss
            pass

        mlflow.set_tags(tags)

        # Your sampling call goes here, inside the same context, so the
        # tags and the sampling land on the same run:
        #   idata = pm.sample(draws=1000, tune=1000, chains=4)

``mlflow.set_tags`` writes run-level tags; pass the same dict to
``mlflow.log_params`` instead if you prefer the Parameters table in the
UI. GPU model, VRAM, core count, total RAM, and driver version land in
every run, which is what cross-run comparisons of time per draw
actually need.

What autolog already logs
=========================

The PyMC-specific layers are covered by :func:`~mlflow_pymc.autolog`,
which no other package can know about:

- The PyMC, PyTensor, ArviZ, xarray, and MLflow versions are logged as
  parameters, so compile-stack drift is visible next to the compute
  environment.
- The effective ``nuts_sampler`` is logged as a parameter (and as
  ``requested_nuts_sampler`` when it differs from the requested one),
  so every run knows which backend actually sampled.

The layers map like this:

.. list-table::
   :header-rows: 1

   * - Layer
     - Source
     - Covered by
   * - CPU / GPU / memory / disk / network usage
     - MLflow system metrics
     - this guide
   * - Hardware identity (GPU model, VRAM, cores, RAM, driver)
     - copy-paste snippet above
     - this guide
   * - Sampling backend (requested vs effective)
     - ``nuts_sampler`` from the idata
     - ``autolog``
   * - Compile stack (PyMC, PyTensor, ArviZ versions)
     - package versions
     - ``autolog``

Use them together and a run in the MLflow UI carries the full picture:
which machine, which backend, which versions, and what the hardware was
doing while it sampled.
