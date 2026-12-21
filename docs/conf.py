"""Sphinx configuration for physioex-zoo (look and feel of the physioex docs)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from physioex_zoo import __version__  # noqa: E402

project = "physioex-zoo"
author = "Guido Gagliardi"
copyright = "2023, Guido Gagliardi"
version = release = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "myst_parser",
]

root_doc = "index"
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "architecture", "_data"]

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3

autodoc_default_options = {"members": True}
autodoc_typehints = "description"
autodoc_mock_imports = ["mamba_ssm", "xlstm"]
napoleon_google_docstring = True
napoleon_numpy_docstring = False

# Intersphinx only towards physioex.
intersphinx_mapping = {"physioex": ("https://guidogagl.github.io/physioex/", None)}

html_theme = "pydata_sphinx_theme"
html_title = f"physioex-zoo {release}"
# The physioex kiwi, unchanged, with a "MODEL ZOO" banner (figures/zoo-logo3/fig.py).
html_logo = "_static/logo/logo-bar.svg"
html_favicon = "_static/logo/favicon.svg"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "external_links": [{"name": "PhysioEx", "url": "https://guidogagl.github.io/physioex/"}],
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/xmai-lab/physioex-model-zoo",
            "icon": "fa-brands fa-github",
        },
        {"name": "Website", "url": "https://guidogagl.github.io/", "icon": "fa-solid fa-globe"},
    ],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "use_edit_page_button": False,
}
html_context = {
    "default_mode": "light",
    "github_user": "xmai-lab",
    "github_repo": "physioex-model-zoo",
    "github_version": "main",
}
