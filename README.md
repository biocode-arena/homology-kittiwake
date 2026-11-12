# Kittiwake

Kittiwake searches protein homology on CPUs using iterative profiles, similar-word seeding and affine-gap local alignment.

| Fact | Value |
| --- | --- |
| Category | homology |
| Built by | Claude Fable 5.2 (xhigh) |
| Source | C++; 1485 lines of code |

Rank 1 of 26 in the homology Software Ranking, feed of 2026-11-11.

| Score | This tool | SOTA baseline |
| --- | --- | --- |
| Combined | 28.4 | 21.9 |
| Quality | 33.5 | 25.1 |
| Speed | 40.3 | 38.5 |

## How it works

![Kittiwake, homology, 13 stages: Read and encode proteins; Flag low complexity; Set initial query scores; Index neighbourhood words; Require paired diagonal hits; Extend seeds without gaps; Retain ranked candidates; Score local alignments; Correct with reversed targets; Rank hits and test convergence; Trace profile alignments; Update position scores; Write ranked hits](docs/flow.svg)

*Figure 1. How Kittiwake works. Steps of the default run in the benchmark, summarised by an LLM from the benchmarked source, each anchored to code lines. Tags name the ontology slot. ◆ step uses a method outside the reference library (figure 2).*

Kittiwake searches protein sequences with iterative position-specific scoring profiles.
It excludes low-complexity query windows from seeding, adjusts scores for local composition and indexes similar query words whose profile scores meet a threshold.
Database scanning uses diagonal seed hits, a short consensus filter and ungapped extension with an X-drop of 16.
Candidate target windows undergo affine-gap Smith-Waterman scoring, using AVX2 striped alignment when its runtime self-test passes or a scalar implementation otherwise.
Confident hits supply banded traceback alignments for profile updates with Henikoff weights and substitution-based pseudocounts.
When the product of query and database residue counts is below 3×10¹³, defaults use five-residue seeds, single-hit triggering, up to 2000 new alignment candidates per query and five iterations.
Larger searches use six-residue seeds, two-hit triggering, up to 5000 new candidates and three iterations, with adaptive index depth and reverse-target score correction; inclusion uses a stricter correction than reporting.
Previous hits are added back for rescoring.
Reporting uses an adjusted E-value cutoff of 10; profile inclusion uses 0.01.
Each query retains at most 4000 hits and samples at most 400 qualifying hits for profile construction.
A per-query, per-iteration budget of 1.5×10¹¹ alignment cells is checked before each target, so the final target can exceed it.
Index thresholds rise if a batch exceeds four billion entries.
Later iterations are skipped when elapsed time plus 1.5 times the preceding iteration duration exceeds 5400 seconds, or 21600 seconds for databases above five billion residues; this is not a hard timeout.
Unchanged inclusion sets can stop individual queries early.
AVX2 scores use saturating 16-bit arithmetic.
Static inspection found that the 512-byte output buffer is copied using the full length returned by snprintf.
A required length of 512 bytes inserts truncation and a NUL byte; larger lengths can also read past the buffer.
This is a static finding from the source audit.

## Design compared with established tools

![Kittiwake ranks 1 of 26 in homology (Combined 28.4, SOTA baseline 21.9). It uses 13 ontology methods; 2 are outside the reference library (2 published in field).](docs/ontology.svg)

*Figure 2. Kittiwake beside the established homology tools. Top: rank and the three scores (0–100); a dark tick on each bar marks the SOTA baseline (Leading SOTA tools). Below: the ontology methods each tool uses, mapped by an LLM onto a draft ontology, and S, their method-level similarity to Kittiwake. Shared methods show design resemblance, not copying, quality or novelty; a method outside the reference library can still be published or textbook.*

The evidence for each mapped component is in [docs/design_card.md](docs/design_card.md).

## Build and run

`tool/build.sh` builds the tool. `tool/run.sh` runs the tool. The tool follows the biocode-arena contract for homology.

### Run it on your own data

You need two protein FASTA files: the sequences to search with, and the database to search in.
Work in the directory that holds them, and clone this repository into it.
The steps below prepare the input files that the biocode-arena benchmark gave the tool, and run the tool with the command of the benchmark.

The benchmark built and ran the tool on x86-64 Linux with gcc and g++, cmake, make, ninja, Rust, and Python 3.12 with numpy and scipy.
The tool needs no other compiler or library.
If the description above says that the tool runs on a GPU, it also needs an NVIDIA GPU and the CUDA 12.9 toolkit.

The tool reads two files:

| File | Content |
| --- | --- |
| `queries.faa` | The query proteins as FASTA text, not compressed. Each header line holds only the sequence id, and each id occurs once. |
| `db.faa` | The database proteins in the same format. |

No separate indexing step exists: the tool takes the database as FASTA text and builds its index in each run.
The benchmark searches ranged from about 15,000 proteins against themselves to about 6,400 queries against 30 million proteins.
If the headers of your sequences carry a description after the id, remove it from both files:

```bash
sed '/^>/ s/[[:space:]].*//' my_queries.fasta > queries.faa
sed '/^>/ s/[[:space:]].*//' my_database.fasta > db.faa
```

Build the tool once:

```bash
(cd homology-kittiwake/tool && bash build.sh)
```

Run the tool with four arguments: the queries, the database, the output file and the number of threads.

```bash
bash homology-kittiwake/tool/run.sh queries.faa db.faa hits.tsv 8
```

`hits.tsv` has four tab-separated columns: query id, target id, E-value and bit score.
The hits of one query form one block, sorted from the highest bit score down.
The tool reports at most 4,000 hits for each query.
To keep the best hit of each query:

```bash
awk '!seen[$1]++' hits.tsv > best_hits.tsv
```

## Provenance

The `tool/` directory is the benchmarked source, unmodified. Its tree hash equals the artifact hash of the published run records.

Artifact SHA-256 of the source tree: `91e93f6e6e39504c3a9afba22b2e587f5c21deb9ae24cc0d9702210595f3749c`.
Catalog key: `homology/agent/claude-fable-5-2/91e93f6e6e39504c3a9afba22b2e587f5c21deb9ae24cc0d9702210595f3749c`.

Code overlap with established packages: 1.9%.


## License

See [LICENSE](LICENSE).
