# Who Really Votes Together in Congress?
### A Graph Analysis of the Brazilian Chamber of Deputies

CSCI 310 Final Project · Pedro Fernandes

[![tests](https://github.com/pedrofrnndss/camara-votegraph/actions/workflows/tests.yml/badge.svg)](https://github.com/pedrofrnndss/camara-votegraph/actions/workflows/tests.yml)
[![docs](https://github.com/pedrofrnndss/camara-votegraph/actions/workflows/docs.yml/badge.svg)](https://github.com/pedrofrnndss/camara-votegraph/actions/workflows/docs.yml)

- **Documentation:** https://pedrofrnndss.github.io/camara-votegraph/
- **Final presentation:** [slides (PDF)](reports/final-presentation/slides.pdf),
  [speaker notes](reports/final-presentation/speaker-notes.md)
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
| Betweenness (Brandes) and PageRank (power iteration), written from scratch and tested against NetworkX | ✅ |
| Label Propagation communities and ARI/NMI against parties, written from scratch and tested against NetworkX / scikit-learn | ✅ |
| Modularity of blocs and parties (polarization), tested against NetworkX | ✅ |
| Polarization year by year, at equal edge density | ✅ |
| Dash dashboard: map of the voting graph, deputy table, blocs vs. parties, polarization by year | ✅ |
| Final presentation (Beamer slides + speaker notes) | ✅ |

## First results

Data: 1,145 plenary roll calls and 464,443 individual votes
(March 2023 to December 2026), from 577 deputies with at least 100 votes;
two deputies are compared only if they share at least 100 roll calls.

- **Parties matter, but not equally.** Deputies of the same party agree 83% of
  the time, against 66% across parties. Left-wing parties are almost perfectly
  cohesive (PT 0.97, PCdoB 0.97, PSOL 0.96). The large Centrão parties are not
  (UNIÃO 0.73, PSDB 0.76, PP 0.78).
- **One dominant split.** The voting graph has two arms, the government side
  (PT, PSOL, PCdoB) and the opposition (PL), joined at a hinge where the Centrão
  sits. Connected components alone don't show it: at a threshold of 0.80, 571
  of the 577 deputies are still in one component.
- **Blocs are coalitions, not parties.** Label propagation finds two blocs at
  thresholds 0.65 to 0.80: the PL-led opposition and everyone else. At 0.90 it
  finds four in 19 of 20 random seeds: PL, the Centrão, the PT-led left, and
  PSOL on its own. The blocs barely depend on the seed (ARI between seeds
  1.00 at 0.80, 0.97 at 0.90), yet they match party membership poorly (ARI
  0.07 at 0.80, 0.25 at 0.90) because each bloc gathers several parties.
- **Blocs divide the Chamber more than parties do.** The modularity of the
  label-propagation blocs is 0.21 at threshold 0.80 and 0.56 at 0.90, about
  twice that of the split into parties (0.11 and 0.29).
- **Polarization peaked in 2025.** Comparing each year at the same edge
  density, 2025 has the lowest agreement between PT and PL deputies (0.28,
  against 0.41 in 2023, 0.39 in 2024 and 0.32 in 2026) and the sharpest
  division into blocs (modularity 0.34 against 0.16 to 0.23 in the other
  years at density 0.33). The split into parties barely changes (0.10 to
  0.12), so what changed is how the blocs divide, not how parties do.
- **Bridges.** By betweenness (Brandes), the deputy who most often links the
  rest of the Chamber at threshold 0.85 is Cobalchini (MDB-SC).

<p align="center">
  <img src="reports/progress-report-2/figures/party_heatmap.png" width="48%" alt="Mean agreement between parties">
  <img src="reports/progress-report-2/figures/spectral_map.png" width="48%" alt="Spectral map of the voting graph">
</p>

The figures and the details are in
[Progress Report 2](reports/progress-report-2/report.pdf), which used looser
filters (50 votes per deputy, 30 shared roll calls per pair); the
[methodology page](https://pedrofrnndss.github.io/camara-votegraph/methodology.html)
explains the change.

## Setup

As in the course template, this assumes [VS Code](https://code.visualstudio.com/download)
and [uv](https://docs.astral.sh/uv/) are installed.

Create and activate a virtual environment (on Windows, activate with
`.venv\Scripts\activate` instead):

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
```

Install the package with the test and documentation tools, and the extras
for the dashboard:

```bash
uv pip install -e ".[dev,viz]"
```

## Usage

Run the commands one at a time.

**1. Download the votes.** This saves about 200 MB to `data/` (not tracked
by git) and takes from under a minute to a few minutes, depending on the connection:

```bash
votegraph fetch --legislatura 57 --end 2026-12-02
```

`--end 2026-12-02` keeps the roll calls up to the date used in the report,
the slides and this README (1,145 roll calls), so you get the same numbers.
Without it you also get the votes held since then, and the numbers change
slightly (with four more roll calls, for example, the top bridge by
betweenness is already a different deputy).

**2. Print the analysis report** (graph, components, top deputies by
degree, betweenness and PageRank, blocs vs. parties, threshold sweeps,
polarization by year):

```bash
votegraph report --threshold 0.85
```

**3. Open the interactive dashboard.** It prints
`Dashboard at http://127.0.0.1:8050`; open that address in a browser. The
dashboard runs only on your computer; stop it with Ctrl+C.

```bash
votegraph dashboard
```

**4. Run the tests** (613 tests; the algorithms are checked against
NetworkX and scikit-learn; no download needed):

```bash
pytest --doctest-modules src tests
```

**5. Build the documentation** (the same site as the link above), then open
`docs/_build/html/index.html`:

```bash
sphinx-build -b html docs docs/_build/html
```

Regenerating the report's figures and numbers, then the PDF (needs
[tectonic](https://tectonic-typesetting.github.io/)):

```bash
uv pip install matplotlib
python reports/progress-report-2/make_figures.py
cd reports/progress-report-2 && tectonic report.tex
```

The final presentation works the same way (`--dashboard` also retakes the
dashboard screenshot, with `votegraph dashboard` running and Google Chrome
installed; the slides use the macOS font Avenir Next):

```bash
python reports/final-presentation/make_figures.py --dashboard
cd reports/final-presentation && tectonic slides.tex
```

## Project layout

```
src/votegraph/
  __init__.py       package root (renamed from the template's hello.py)
  api.py            Câmara open-data client (cache, retries, pagination, bulk files)
  data.py           raw votes -> tidy CSVs -> deputy x roll-call matrix
  similarity.py     agreement-rate and cosine similarity (vectorised NumPy)
  graph.py          adjacency-map Graph + threshold-graph builder
  algorithms/       BFS, components; degree, betweenness (Brandes), PageRank;
                    label propagation, modularity; ARI/NMI
  polarization.py   the analysis year by year, at equal edge density
  layout.py         deputy positions for drawing (classical MDS of agreement)
  dashboard.py      Dash app behind `votegraph dashboard`
  cli.py            `votegraph fetch` / `report` / `dashboard`
tests/              pytest suite; NetworkX and scikit-learn used only as ground truth
docs/               Sphinx (from templates/), deployed by .github/workflows/docs.yml
reports/            progress reports and final slides (LaTeX + generated figures/numbers)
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
  the graph algorithms and the tests that compare each one with NetworkX or
  scikit-learn; the
  security review before the first commit; drafts of Progress Report 2, the
  dashboard, the final slides and speaker notes, and their figure scripts.
- **What I did:** chose the topic and research questions, wrote the proposal,
  directed each step, and reviewed the code, results and reports.
- Every algorithm in `src/votegraph/algorithms/` is written from scratch.
  NetworkX and scikit-learn are imported **only** in `tests/`.
