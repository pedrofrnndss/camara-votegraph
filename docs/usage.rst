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
   votegraph report --method cosine --threshold 0.7 --min-votes 200

Options:

``--threshold``
    Minimum similarity for an edge.
``--method``
    ``agreement`` (share of identical votes) or ``cosine``.
``--min-votes``
    Ignore deputies with fewer roll-call votes (short-term substitutes).
    Default 100.
``--min-common``
    Pairs need at least this many shared roll calls to be compared.
    Default 100; see :doc:`methodology` for why.

Dashboard
---------

.. code-block:: bash

   pip install -e ".[viz]"        # Dash and Plotly
   votegraph dashboard            # then open http://127.0.0.1:8050

An interactive page with the same analysis as the report: the voting graph
(one dot per deputy, coloured by party group, sized by degree, betweenness or
PageRank), a sortable table of every deputy, the party-by-bloc heatmap,
party cohesion, and polarization year by year. A slider changes the
similarity threshold; a dropdown highlights one party. Every chart has a
table view and a dark theme. Starting it takes a few seconds (the year-by-year
analysis runs once); the first visit to each threshold takes one or two more.

The server listens only on this computer (``--host 127.0.0.1``, the default)
and runs without Dash's debug mode. ``--port`` changes the port; ``--data``
the folder with ``votes.csv``.

Python API
----------

.. code-block:: python

   from votegraph.data import load_votes, vote_matrix, deputy_table
   from votegraph.similarity import similarity_matrix
   from votegraph.graph import build_threshold_graph
   from votegraph.algorithms import (
       adjusted_rand_index, betweenness_centrality, connected_components,
       degree_centrality, label_propagation, membership, modularity, pagerank,
   )

   votes = load_votes("data")
   m = vote_matrix(votes, min_votes=100)
   sim = similarity_matrix(m, "agreement", min_common=100)
   g = build_threshold_graph(sim, m.index.tolist(), threshold=0.85)
   comps = connected_components(g)
   bridges = betweenness_centrality(g)   # Brandes, O(VE)
   pr = pagerank(g, alpha=0.85)          # power iteration

   # Voting blocs vs. parties (question a)
   communities = label_propagation(g, seed=0)
   blocs = membership(communities)
   party = deputy_table(votes)["partido"]
   ids = m.index.tolist()
   ari = adjusted_rand_index([party[d] for d in ids], [blocs[d] for d in ids])

   # Polarization (question c): how sharply the blocs divide the graph
   q = modularity(g, communities, weighted=False)

   # ... and year by year, at equal edge density
   from votegraph.polarization import polarization_by_year
   table = polarization_by_year(votes)   # one row per (year, density)
