"""Command-line interface.

Usage
-----
.. code-block:: bash

    # 1. download (cached; safe to interrupt and re-run)
    votegraph fetch --legislatura 57

    # 2. analyse
    votegraph report --threshold 0.85

Run ``votegraph <command> --help`` for all options.

| Author: Pedro Fernandes
| Date: 2026 December 03
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from votegraph.algorithms import connected_components, degree_centrality, top_k
from votegraph.data import deputy_table, fetch_legislature, load_votes, vote_matrix
from votegraph.graph import Graph, build_threshold_graph
from votegraph.similarity import similarity_matrix

RULE = "=" * 72
SUB = "-" * 72


def _party_mix(graph: Graph, nodes, k: int = 4) -> str:
    counts = Counter(graph.node_attrs[n].get("partido", "?") for n in nodes)
    top = ", ".join(f"{p} {c}" for p, c in counts.most_common(k))
    rest = len(counts) - k
    return top + (f", +{rest} parties" if rest > 0 else "")


def _label(graph: Graph, node) -> str:
    a = graph.node_attrs[node]
    return f"{a.get('nome', node)} ({a.get('partido', '?')}-{a.get('uf', '?')})"


def build_report(
    votes: pd.DataFrame,
    threshold: float,
    method: str = "agreement",
    min_votes: int = 50,
    min_common: int = 30,
    top: int = 10,
) -> str:
    """Run the milestone-1 analysis and return it as formatted text.

    Parameters
    ----------
    votes : pandas.DataFrame
        Long-format votes from :func:`votegraph.data.load_votes`.
    threshold : float
        Similarity threshold for an edge.
    method : {"agreement", "cosine"}, default "agreement"
    min_votes : int, default 50
        Exclude deputies with fewer roll-call votes.
    min_common : int, default 30
        Minimum shared roll calls for a pair to be comparable.
    top : int, default 10
        Rows in the centrality ranking.

    Returns
    -------
    str
        The report.
    """
    deps = deputy_table(votes)
    m = vote_matrix(votes, min_votes=min_votes)
    ids = m.index.tolist()
    if len(ids) < 2:
        raise ValueError(
            f"only {len(ids)} deputies have >= {min_votes} votes; lower --min-votes"
        )
    sim = similarity_matrix(m, method=method, min_common=min_common)
    attrs = deps.loc[ids, ["nome", "partido", "uf"]].to_dict("index")
    g = build_threshold_graph(sim, ids, threshold, node_attrs=attrs)

    out: list[str] = []
    w = out.append
    w(RULE)
    w("WHO REALLY VOTES TOGETHER? - Brazilian Chamber of Deputies")
    w(RULE)
    dates = pd.to_datetime(votes["data"])
    w(f"Period            : {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}")
    w(f"Roll-call votes   : {votes['votacao_id'].nunique():,}")
    w(f"Individual votes  : {len(votes):,}")
    w(f"Deputies (all)    : {len(deps):,}   kept (>= {min_votes} votes): {len(ids):,}")
    w(f"Similarity        : {method}, pairs need >= {min_common} shared roll calls")
    tri = sim[np.triu_indices_from(sim, k=1)]
    tri = tri[~np.isnan(tri)]
    if tri.size:
        q = np.percentile(tri, [10, 50, 90])
        w(f"Pair similarity   : p10={q[0]:.3f}  median={q[1]:.3f}  p90={q[2]:.3f}")

    w("")
    w(SUB)
    w(f"GRAPH  (edge if similarity >= {threshold})")
    w(SUB)
    w(f"Nodes             : {len(g):,}")
    w(f"Edges             : {g.number_of_edges():,}")
    w(f"Density           : {g.density():.4f}")
    comps = connected_components(g)
    isolated = sum(1 for c in comps if len(c) == 1)
    w(f"Components        : {len(comps):,}  ({isolated} isolated deputies)")
    w("")
    for i, c in enumerate([c for c in comps if len(c) > 1][:5], 1):
        w(f"  #{i}  {len(c):>4} deputies  [{_party_mix(g, c)}]")

    w("")
    w(SUB)
    w(f"TOP {top} BY DEGREE CENTRALITY  (share of colleagues they vote like)")
    w(SUB)
    for rank, (node, c) in enumerate(top_k(degree_centrality(g), top), 1):
        w(f"{rank:>3}. {_label(g, node):<48} {c:.3f}  (deg {g.degree(node)})")

    w("")
    w(SUB)
    w("THRESHOLD SWEEP")
    w(SUB)
    w(f"{'threshold':>9} {'edges':>8} {'density':>8} {'comps':>6} {'largest':>8} {'isolated':>9}")
    for t in np.round(np.arange(0.60, 0.96, 0.05), 2):
        gt = build_threshold_graph(sim, ids, float(t))
        ct = connected_components(gt)
        w(f"{t:>9.2f} {gt.number_of_edges():>8,} {gt.density():>8.4f} {len(ct):>6} "
          f"{len(ct[0]):>8} {sum(len(c) == 1 for c in ct):>9}")
    w(RULE)
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``votegraph`` console script.

    Parameters
    ----------
    argv : list of str, optional
        Arguments (defaults to ``sys.argv[1:]``).

    Returns
    -------
    int
        Process exit code.
    """
    p = argparse.ArgumentParser(prog="votegraph", description=__doc__.splitlines()[0])
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download roll-call votes from the Câmara API")
    f.add_argument("--legislatura", type=int, default=57)
    f.add_argument("--data", type=Path, default=Path("data"), help="output directory")
    f.add_argument("--start", type=date.fromisoformat)
    f.add_argument("--end", type=date.fromisoformat)
    f.add_argument("--max-votacoes", type=int, help="limit (for quick tests)")
    f.add_argument("--source", choices=["bulk", "api"], default="bulk",
                   help="bulk = yearly CSV dumps (fast); api = one request per vote")
    f.add_argument("--workers", type=int, default=2, help="parallel requests (api source)")
    f.add_argument("--refresh", action="store_true", help="re-download cached bulk files")

    r = sub.add_parser("report", help="print the command-line analysis report")
    r.add_argument("--data", type=Path, default=Path("data"))
    r.add_argument("--threshold", type=float, default=0.85)
    r.add_argument("--method", choices=["agreement", "cosine"], default="agreement")
    r.add_argument("--min-votes", type=int, default=50)
    r.add_argument("--min-common", type=int, default=30)
    r.add_argument("--top", type=int, default=10)

    args = p.parse_args(argv)
    if args.cmd == "report" and not (args.data / "votes.csv").exists():
        p.error(f"{args.data}/votes.csv not found; run `votegraph fetch` first")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    if args.cmd == "fetch":
        def progress(done: int, total: int) -> None:
            if args.source == "bulk" or done % 50 == 0 or done == total:
                unit = "years" if args.source == "bulk" else "votes"
                print(f"\r  {done}/{total} {unit}", end="", file=sys.stderr, flush=True)

        votes, votacoes = fetch_legislature(
            args.legislatura, args.data, source=args.source, start=args.start,
            end=args.end, max_votacoes=args.max_votacoes, workers=args.workers,
            refresh=args.refresh, progress=progress,
        )
        print(f"\nSaved {len(votacoes):,} roll calls / {len(votes):,} votes to {args.data}/")
        return 0

    votes = load_votes(args.data)
    try:
        print(build_report(votes, args.threshold, args.method, args.min_votes,
                           args.min_common, args.top))
    except ValueError as err:
        p.error(str(err))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
