# Final presentation: speaker notes

About 4 minutes at a relaxed pace (8 slides, ~30 s each). Numbers match
`generated/numbers.tex`; if the data is re-downloaded and the numbers change,
update these notes too.

---

**1. Title** (~15 s)

Hi, I'm Pedro. My project asks a simple question: who really votes together in
Brazil's Chamber of Deputies? I turned four years of roll-call votes into a
graph and let the graph answer.

**2. The question** (~30 s)

Party labels tell you who *should* vote together, but Brazil has more than
twenty parties, and many of them are loose. So I asked three things. One: do the
groups that actually vote together match the parties? Two: which deputies
connect the camps? Three: how divided is the Chamber, and is that changing? The
data is every plenary roll call of the current legislature: 1,145 roll calls,
about 464 thousand individual votes, 577 deputies.

**3. Method** (~35 s)

Each vote becomes a number: yes is plus one, no or obstruction is minus one,
abstention is zero. For every pair of deputies I compute agreement, the share of
the roll calls they both attended where they voted the same way. Each deputy is a
node, and two deputies get an edge when they agree at least 85% of the time,
which gives about 35 thousand edges. On that graph I run components,
betweenness, PageRank, label propagation and modularity. I wrote every one of
these myself; NetworkX and scikit-learn appear only in the test suite, to check
my results. And I never trust a single threshold: I sweep it.

**4. The map** (~35 s)

This is a screenshot of the project's interactive dashboard. Deputies who vote
alike sit close together. The picture has one dominant split: on the left, the
government arm, PT, PSOL and PCdoB, where PT deputies vote alike 97% of the time.
On the right, the opposition arm, the PL. In between, at the hinge, the Centrão
parties, which do not vote as units: UNIÃO's deputies agree with each other only
73% of the time. Overall, two deputies from the same party agree 83% of the time,
against 66% across parties.

**5. (a) Blocs vs. parties** (~35 s)

To find the blocs I used label propagation, which only sees the votes, never the
parties. At threshold 0.80 it finds two blocs: the PL-led opposition against
everyone else. At 0.90 it finds four: PSOL, a PT-led left, the Centrão, and a
PL-led right, in 19 of 20 random seeds. The match with parties is weak: an
adjusted Rand index of 0.07 and 0.25. You can see why in the heatmap: UNIÃO, PP
and MDB are split across blocs. The blocs are coalitions, not parties.

**6. (b) Bridges** (~30 s)

For bridges I used betweenness, Brandes' algorithm: how many shortest paths
between other deputies pass through you. The top bridges are Centrão and PL
deputies sitting between the two arms. The top one, Cobalchini from MDB, stays
first under every filter I tried. The most connected deputy, Antonio Brito from
PSD, votes like 55% of the whole Chamber, and PageRank puts him first too.

**7. (c) Polarization** (~35 s)

For polarization I used modularity, which measures how cleanly a partition
splits the graph. On the left: at every threshold, the voting blocs split the
Chamber about twice as sharply as the parties do. On the right, year by year:
the average agreement between PT and PL deputies fell from 41% in 2023 to 28% in
2025, and bloc modularity peaked in the same year. To compare years fairly, each
year's graph keeps the same share of edges.

**8. Takeaways** (~25 s)

So: the Chamber votes as two camps, not twenty parties; the middle holds the
bridges; and polarization moves, peaking in 2025. Two caveats: the Speaker sets
the agenda, so agreement also reflects what gets voted, and results depend on
the threshold, which is why I report sweeps. Next, I'd run the same analysis on
the previous legislature. Thank you, and I'm happy to take questions.
