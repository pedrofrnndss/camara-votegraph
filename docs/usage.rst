Usage
=====

Installation
------------

.. code-block:: bash

   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev]"

Download the data
-----------------

The 57th Legislature (2023-2027), from the Chamber's yearly bulk CSV files.
This saves about 200 MB and takes from under a minute to a few minutes:

.. code-block:: bash

   votegraph fetch --legislatura 57 --end 2026-12-02

``--end 2026-12-02`` keeps the roll calls up to the date used in the reports
and slides (1,145 roll calls), so the numbers match. Without it the download
also includes later votes, and the numbers change slightly.

The per-vote REST API is also available, for example for a quick test with
100 roll calls (it is much slower for the whole legislature):

.. code-block:: bash

   votegraph fetch --legislatura 57 --source api --max-votacoes 100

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

Install the ``viz`` extra (Dash and Plotly), start the dashboard, then open
http://127.0.0.1:8050 in a browser:

.. code-block:: bash

   pip install -e ".[viz]"
   votegraph dashboard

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
