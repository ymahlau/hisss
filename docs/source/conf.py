# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import tomllib
from pathlib import Path

from sphinx import addnodes

root_path = Path(__file__).parents[2]

with open(root_path / "pyproject.toml", "rb") as f:
    data = tomllib.load(f)

project = data["project"]["name"]
author = data["project"]["authors"][0]["name"]
release = data["project"]["version"]
copyright = f"2026, {author}"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx_autodoc_typehints",
    "myst_nb",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
]

templates_path = ["_templates"]
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_book_theme"
html_static_path = ["_static"]
html_css_files = [
    "custom.css",
]
html_favicon = "_static/favicon.ico"
html_logo = "_static/hisss_logo.jpg"

html_theme_options = {
    "repository_url": "https://github.com/ymahlau/hisss",
    "repository_branch": "main",
    "use_repository_button": True,
}

napoleon_google_docstring = True
# An attribute from the section "Attributes" becomes a field, so that autodoc does not describe it a second time.
napoleon_use_ivar = True
autosummary_generate = True

autodoc_default_options = {
    "members": True,  # The page of a class also shows its methods
    "undoc-members": False,  # Don't document members without docstrings
}

# The table of contents of a page shows a method without the name of its class.
toc_object_entries_show_parents = "hide"

# Text in single backticks is code.
default_role = "code"

# The notebooks are stored with their outputs and are not executed during the build.
nb_execution_mode = "off"
nb_output_stderr = "remove"

myst_enable_extensions = [
    "amsmath",
    "dollarmath",
]

# MathJax configuration (optional, for customization)
mathjax3_config = {
    "tex": {
        "inlineMath": [["$", "$"], ["\\(", "\\)"]],
        "displayMath": [["$$", "$$"], ["\\[", "\\]"]],
    }
}


def sort_api_sidebar(app, doctree):
    """The sidebar lists the pages of the API in alphabetical order, so that a user finds a name fast. The page of the
    API itself keeps its sections. This function moves the entries of all tables of that page into the first table
    and sorts them.
    """
    if app.env.docname != "api":
        return
    toctrees = list(doctree.findall(addnodes.toctree))
    entries = [entry for toctree in toctrees for entry in toctree["entries"]]
    entries.sort(key=lambda entry: entry[1].lower())
    for toctree in toctrees:
        toctree["entries"] = []
        toctree["includefiles"] = []
    toctrees[0]["entries"] = entries
    toctrees[0]["includefiles"] = [docname for _, docname in entries]


def setup(app):
    # The priority 400 makes the sort of the sidebar run before Sphinx collects the entries of the sidebar.
    app.connect("doctree-read", sort_api_sidebar, priority=400)
