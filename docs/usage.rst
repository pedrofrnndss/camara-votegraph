Usage
=====

Installation
------------

.. code-block:: bash

   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev]"

Download the data
-----------------

.. code-block:: bash

   votegraph fetch --legislatura 57          # 2023-2027, bulk CSV dumps (~5 min)
   votegraph fetch --legislatura 57 --source api --max-votacoes 100   # per-vote API

Everything downloaded is cached under ``data/cache`` so re-runs are instant.
``data/votes.csv`` (one row per individual vote) and ``data/votacoes.csv``
(one row per roll call) are written for the analysis.

Command-line report
-------------------

.. code-block:: bash

   votegraph report --threshold 0.85
   votegraph report --method cosine --threshold 0.7 --min-votes 100

Options:

``--threshold``
    Minimum similarity for an edge.
``--method``
    ``agreement`` (share of identical votes) or ``cosine``.
``--min-votes``
    Ignore deputies with fewer roll-call votes (short-term substitutes).
``--min-common``
    Pairs need at least this many shared roll calls to be compared.

Python API
----------

.. code-block:: python

   from votegraph.data import load_votes, vote_matrix, deputy_table
   from votegraph.similarity import similarity_matrix
   from votegraph.graph import build_threshold_graph
   from votegraph.algorithms import connected_components, degree_centrality

   votes = load_votes("data")
   m = vote_matrix(votes, min_votes=50)
   sim = similarity_matrix(m, "agreement", min_common=30)
   g = build_threshold_graph(sim, m.index.tolist(), threshold=0.85)
   comps = connected_components(g)
