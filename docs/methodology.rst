Methodology
===========

Data
----

Source: the `Câmara dos Deputados open-data portal
<https://dadosabertos.camara.leg.br/>`_ — no API key needed.

* Only **Plenary** votes (``idOrgao = 180``) are used: committee votes involve
  only a subset of deputies.
* Only **roll-call** (*nominal*) votes have individual records; symbolic votes
  (about 70% of plenary votes) are dropped automatically.
* Two equivalent sources are supported: the yearly bulk CSV files
  (``/arquivos/votacoes`` and ``/arquivos/votacoesVotos``, the default) and
  the REST API (``/votacoes`` and ``/votacoes/{id}/votos``). The bulk files
  avoid thousands of rate-limited requests; downloads resume automatically
  when the server drops the connection.

Vote encoding
-------------

=============  ========  ======================================================
``tipoVoto``   value     rationale
=============  ========  ======================================================
Sim            +1
Não            −1
Obstrução      −1        obstruction is a tactic to block the measure
Abstenção       0
Artigo 17      missing   the Speaker does not vote (Internal Rules, art. 17)
(absent)       missing   absence is not treated as disagreement
=============  ========  ======================================================

Similarity
----------

See :mod:`votegraph.similarity`. Both measures use only roll calls where
*both* deputies voted; pairs with fewer than ``min_common`` shared roll calls
are left undefined (no edge).

Graph
-----

:func:`votegraph.graph.build_threshold_graph` connects every pair with
similarity ``>= threshold`` (edge weight = similarity). Deputies with no
qualifying partner remain as isolated nodes.

Algorithms (from scratch)
-------------------------

==============================  ============================  ==================
Algorithm                       Module                        Status
==============================  ============================  ==================
BFS / connected components      :mod:`~votegraph.algorithms`  done (milestone 1)
Degree centrality               :mod:`~votegraph.algorithms`  done (milestone 1)
Betweenness (Brandes)                                         milestone 2
PageRank (power iteration)                                    milestone 2
Label Propagation communities                                 milestone 2
Girvan–Newman (stretch)                                       milestone 3
ARI / NMI vs. parties                                         milestone 2
Modularity (polarization)                                     milestone 2
==============================  ============================  ==================

Each implemented algorithm is compared with its NetworkX counterpart on a
suite of graphs (paths, stars, cliques, barbells, Zachary's karate club and
random :math:`G(n, p)` graphs) in ``tests/``.
