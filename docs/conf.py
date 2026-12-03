# Configuration file for the Sphinx documentation builder.
#
# Generated from the CSCI310 template (templates/conf.py.jinja) and extended
# for this project. For a full list of options see:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'camara-votegraph'
copyright = '2026, Pedro Fernandes'
author = 'Pedro Fernandes'
release = '0.1.0'

import os
import sys
sys.path.insert(0, os.path.abspath('../src'))

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.coverage',
    'sphinx.ext.napoleon',      # NumPy-style docstrings
    'sphinx.ext.autosummary',   # one page per module (docs/api/)
    'sphinx.ext.viewcode',      # "[source]" links
    'sphinx.ext.mathjax',       # formulas in docstrings
]

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
autodoc_default_options = {'members': True, 'show-inheritance': True}
autodoc_typehints = 'description'
autodoc_member_order = 'bysource'
autosummary_generate = True

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'furo'
html_title = 'camara-votegraph: Who Really Votes Together?'
html_static_path = ['_static']
