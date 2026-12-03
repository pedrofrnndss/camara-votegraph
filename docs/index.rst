Who Really Votes Together in Congress?
======================================

*A graph analysis of the Brazilian Chamber of Deputies* — CSCI 310 final
project by Pedro Fernandes.

Every deputy is a node; two deputies are joined by an edge when they vote the
same way often enough (above a similarity threshold). The structure that
emerges answers three questions:

(a) Do the voting blocs that emerge from the data match the official parties?
(b) Which deputies act as **bridges** between blocs?
(c) How **polarized** is the Chamber?

All graph algorithms are implemented from scratch and validated against
NetworkX in the test suite.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   usage
   methodology
   api/index
