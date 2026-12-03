# Who Really Votes Together in Congress?
### A Graph Analysis of the Brazilian Chamber of Deputies

CSCI 310 Final Project · Pedro Fernandes

[![tests](https://github.com/pedrofrnndss/camara-votegraph/actions/workflows/tests.yml/badge.svg)](https://github.com/pedrofrnndss/camara-votegraph/actions/workflows/tests.yml)
[![docs](https://github.com/pedrofrnndss/camara-votegraph/actions/workflows/docs.yml/badge.svg)](https://github.com/pedrofrnndss/camara-votegraph/actions/workflows/docs.yml)

- **Documentation:** https://pedrofrnndss.github.io/camara-votegraph/
- **Latest report:** [Progress Report 2 (PDF)](reports/progress-report-2/report.pdf)

---

## The problem

Brazil's Chamber of Deputies has 513 seats spread across 20+ parties, and party
labels say little about how deputies actually vote. This project downloads
every plenary **roll-call vote** of the 57th Legislature (2023–2027) and builds
a graph:

- **node**: a deputy
- **edge**: two deputies who voted the same way in at least a threshold share of
  the roll calls they both attended (e.g. 85%)

The structure that emerges answers three questions:

1. Do the voting blocs found in the data **match the official parties**?
2. Which deputies are **bridges** between blocs?
3. How **polarized** is the Chamber? (Stretch goal: compare with the 56th
   Legislature, 2019–2023.)

## What has been done

| Milestone | Status |
|---|---|
| Proposal | ✅ |
| Repository from the course template, Sphinx docs (NumPy docstrings), CI for tests and docs | ✅ |
| Data client: bulk CSV + REST API, disk cache, retries, resumable downloads | ✅ |
| Vote matrix and similarity (agreement rate, cosine) | ✅ |
| Threshold graph | ✅ |
| BFS, connected components, degree centrality, written from scratch and tested against NetworkX | ✅ |
| Command-line report | ✅ |
| Progress Report 2 | ✅ |
| Betweenness (Brandes), PageRank, Label Propagation, ARI/NMI, modularity | ⏳ next |
| Dash dashboard | ⏳ |

## First results

Data: 1,145 plenary roll calls and 464,443 individual votes
(March 2023 to December 2026), from 626 deputies with at least 50 votes.

- **Parties matter, but not equally.** Deputies of the same party agree 83% of
  the time, against 67% across parties. Left-wing parties are almost perfectly
  cohesive (PT 0.97, PCdoB 0.97, PSOL 0.96). The large Centrão parties are not
  (UNIÃO 0.74, PSDB 0.76, PP 0.78).
- **One dominant split.** The voting graph has two arms, the government side
  (PT, PSOL, PCdoB) and the opposition (PL), joined at a hinge where the Centrão
  sits. Connected components alone don't show it: up to a threshold of 0.80 the
  whole Chamber is a single component.

<p align="center">
  <img src="reports/progress-report-2/figures/party_heatmap.png" width="48%" alt="Mean agreement between parties">
  <img src="reports/progress-report-2/figures/spectral_map.png" width="48%" alt="Spectral map of the voting graph">
</p>

Details in [Progress Report 2](reports/progress-report-2/report.pdf).

## Setup

As in the course template, this assumes [VS Code](https://code.visualstudio.com/download)
and [uv](https://docs.astral.sh/uv/) are installed.

```bash
uv venv .venv --python 3.12
source .venv/bin/activate            # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
```

## Usage

```bash
votegraph fetch --legislatura 57      # ~5 min the first time, cached afterwards
votegraph report --threshold 0.85     # command-line report
pytest --doctest-modules src tests    # 194 tests, algorithms checked against NetworkX
sphinx-build -b html docs docs/_build/html   # documentation
```

Regenerating the report's figures and numbers, then the PDF (needs
[tectonic](https://tectonic-typesetting.github.io/)):

```bash
uv pip install matplotlib
python reports/progress-report-2/make_figures.py
cd reports/progress-report-2 && tectonic report.tex
```

## Project layout

```
src/votegraph/
  __init__.py       package root (renamed from the template's hello.py)
  api.py            Câmara open-data client (cache, retries, pagination, bulk files)
  data.py           raw votes -> tidy CSVs -> deputy x roll-call matrix
  similarity.py     agreement-rate and cosine similarity (vectorised NumPy)
  graph.py          adjacency-map Graph + threshold-graph builder
  algorithms/       BFS, connected components, degree centrality (more to come)
  cli.py            `votegraph fetch` / `votegraph report`
tests/              pytest suite; NetworkX used only as ground truth
docs/               Sphinx (from templates/), deployed by .github/workflows/docs.yml
reports/            progress reports (LaTeX + generated figures/numbers)
```

## Data

From [Dados Abertos da Câmara dos Deputados](https://dadosabertos.camara.leg.br/).
No API key is needed.

- Yearly bulk files: `arquivos/votacoes/csv/votacoes-{year}.csv` and
  `arquivos/votacoesVotos/csv/votacoesVotos-{year}.csv` (default source)
- REST API v2: `/votacoes`, `/votacoes/{id}/votos`, `/deputados`
  (`--source api`)

Only Plenary roll-call votes are used. Encoding: *Sim* = +1, *Não* and
*Obstrução* = −1, *Abstenção* = 0. *Artigo 17* (the Speaker) and absences are
missing values. The downloaded data lives in `data/`, which is git-ignored and
reproducible with `votegraph fetch`.

## How AI was used

This project is developed with help from **Claude (Anthropic)**, used through
Claude Code. Commits it helped write carry a `Co-Authored-By: Claude` line.

- **What AI did:** scaffolding (package layout, `pyproject.toml`, Sphinx config,
  GitHub Actions); first versions of the API client, the similarity functions,
  the graph algorithms and the tests that compare each one with NetworkX; the
  security review before the first commit; and drafts of Progress Report 2 and
  its figure script.
- **What I did:** chose the topic and research questions, wrote the proposal,
  directed each step, and reviewed the code, results and reports.
- Every algorithm in `src/votegraph/algorithms/` is written from scratch.
  NetworkX is imported **only** in `tests/`.
