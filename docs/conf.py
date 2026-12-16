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
"""Sphinx configuration for the mlflow-pymc documentation."""

import mlflow_pymc

# -- Project information -----------------------------------------------------

project = "mlflow-pymc"
copyright = "2022 - 2026, PyMC Developers"
author = "PyMC Developers"

# The full version, including alpha/beta/rc tags
release = mlflow_pymc.__version__
# The short version, without any local suffixes
version = release.split("+")[0] if "+" in release else release

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

autosummary_generate = True

# The suffix(es) of source filenames.
source_suffix = ".rst"

# The master toctree document.
master_doc = "index"

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = "sphinx"

# -- Options for HTML output -------------------------------------------------

html_theme = "pymc_sphinx_theme"

# https://pydata-sphinx-theme.readthedocs.io/en/latest/user_guide/configuring.html
html_theme_options = {
    "collapse_navigation": True,
    "show_toc_level": 2,
    "navigation_depth": 4,
    "search_bar_text": "Search within mlflow-pymc...",
    "use_search_override": True,
    "logo": {"text": project},
    "icon_links": [
        {
            "url": "https://github.com/pymc-devs/mlflow-pymc",
            "icon": "fa-brands fa-github",
            "name": "GitHub",
        },
    ],
}

html_context = {
    "github_user": "pymc-devs",
    "github_repo": "mlflow-pymc",
    "github_version": "main",
    "doc_path": "docs",
    "default_mode": "light",
}

# -- Extension configuration -------------------------------------------------

# mlflow.org is left out: it 403s its objects.inv inventory, and the
# MLflow links in the guides are plain URLs anyway.
intersphinx_mapping = {
    "pymc": ("https://www.pymc.io/projects/docs/en/stable/", None),
    "pytensor": ("https://pytensor.readthedocs.io/en/latest/", None),
    "arviz": ("https://python.arviz.org/en/stable/", None),
}
