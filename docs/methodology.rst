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

The command-line defaults are ``--min-common 100`` and ``--min-votes 100``.
An agreement rate :math:`p` estimated from :math:`n` shared roll calls has
standard error :math:`\sqrt{p(1-p)/n}`: near :math:`p = 0.85` that is about
0.065 for :math:`n = 30` but 0.036 for :math:`n = 100`, that is, larger and
smaller, respectively, than the 0.05 steps between the thresholds we compare.
A deputy with fewer
than 100 votes could never share 100 roll calls with anyone, so the vote
minimum matches. This keeps 577 deputies (median 890 votes).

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
Betweenness (Brandes)           :mod:`~votegraph.algorithms`  done (milestone 2)
PageRank (power iteration)      :mod:`~votegraph.algorithms`  done (milestone 2)
Label Propagation communities   :mod:`~votegraph.algorithms`  done (milestone 2)
Girvan–Newman (stretch)                                       milestone 3
ARI / NMI vs. parties           :mod:`~votegraph.algorithms`  done (milestone 2)
Modularity (polarization)       :mod:`~votegraph.algorithms`  done (milestone 2)
==============================  ============================  ==================

Each implemented algorithm is compared with its NetworkX counterpart on a
suite of graphs (paths, stars, cliques, barbells, Zachary's karate club and
random :math:`G(n, p)` graphs) in ``tests/``; ARI and NMI are compared with
scikit-learn. Label propagation is randomized, so it is checked in two ways:
with the same seed it returns exactly NetworkX's communities, and on graphs
with planted blocs it recovers them. On the real 57th-Legislature
graph, betweenness matches NetworkX exactly and PageRank to within
:math:`10^{-11}`.

Polarization
------------

Polarization is measured with modularity
(:func:`~votegraph.algorithms.communities.modularity`), computed twice at each
threshold: for the blocs found by label propagation (averaged over random
seeds) and for the partition into parties. The first says how sharply the
Chamber divides into voting blocs; the gap between the two says how much
better blocs describe the votes than parties do. Modularity depends on the
threshold, so values are only compared at the same threshold, or, when
comparing periods with different similarity levels, at the same edge
density.

**Year by year** (:func:`~votegraph.polarization.polarization_by_year`), each
calendar year gets its own vote matrix and similarity (filters of 50 votes
and 50 shared roll calls, since a year has only 143–429 roll calls) and its
own threshold, chosen so that the graph keeps the same share of pairs as
edges (densities 0.33 and 0.10, close to thresholds 0.80 and 0.90 on the
whole legislature). Three numbers are reported per year:

* the mean agreement between PT and PL deputies: the *size* of the gap
  between government and main opposition;
* the modularity of the year's label-propagation blocs and of its parties:
  how *cleanly* the camps separate.

These differ: two camps that agree on most votes are still perfectly
separated if every deputy is closer to their own camp. Modularity drops only
when the camps overlap. Differences between years also reflect what was put
to a vote, not only how deputies behaved.

.. note::

   **Why the defaults went up.** Progress Report 2 used ``--min-votes 50``
   and ``--min-common 30``. Substitutes and deputies with short terms are then
   compared on few roll calls, all from the same period, so their similarity
   is noisy and they can look close to both camps: five of the top 10 by
   betweenness and six of the top 10 by PageRank had at most 101 votes (the
   median was 861). With both minimums at 100, at most two of the top 10 in
   any ranking have fewer than 200 votes, and Cobalchini (MDB-SC) is the top
   bridge, as he is in every setting we tried with 100 to 300 shared roll
   calls. The
   command-line report still prints each deputy's vote count next to these
   rankings.

Drawing the graph
-----------------

The dashboard places each deputy with classical multidimensional scaling
(:func:`~votegraph.layout.classical_mds`) of the dissimilarity
:math:`1 - \text{agreement}`: deputies who vote alike are drawn close
together, and the positions do not depend on the threshold, so moving the
slider only adds or removes edges. The first axis alone holds 43% of the
variance; it runs from the PT and its allies to the PL, with the Centrão in
between, lower down. Positions are only for drawing: no measure uses them.

Progress Report 2 drew a spectral map of the graph at threshold 0.85
(eigenvectors of the normalized Laplacian). With the stricter filters, that
map puts most deputies of each camp at almost the same point, so it was
replaced here; force-directed layouts tried first gave dense, unreadable
clusters.
