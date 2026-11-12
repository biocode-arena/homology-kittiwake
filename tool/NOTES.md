# Kittiwake 0.1.0

Kittiwake is an iterative profile protein homology search tool written from
scratch for this benchmark (one C++17 file, `kittiwake.cpp`, no dependencies,
CPU only; AVX2 when available, scalar fallback otherwise).

Shape: **query-indexed similar-k-mer seeding -> diagonal one-hit / two-hit
filter -> cheap window score -> x-drop ungapped extension -> striped
Smith-Waterman -> PSSM built from confident hits -> search again with the
PSSM**. No GPU is used.

## Files

- `run.sh <queries.faa> <db.faa> <out.tsv> <threads>`: entry point. It runs
  `build.sh` first if the binaries are missing, then uses `kittiwake_avx2`
  when that binary's `--selftest` succeeds on the current CPU and
  `kittiwake_scalar` otherwise.
- `build.sh`: compiles `kittiwake.cpp` twice with
  `g++ -O3 -std=c++17 -pthread -fno-math-errno`: once plain
  (`kittiwake_scalar`, scalar Smith-Waterman) and once with `-mavx2`
  (`kittiwake_avx2`, striped SIMD Smith-Waterman). About 15 s.
- `kittiwake.cpp`: everything.
- `tool.json`: name and version.

Extra `key=value` arguments after the thread count override any parameter
(used during development only; `run.sh` passes none).

## Algorithm

1. **Input.** Both FASTA files are read in 192 MB segments and parsed by all
   threads into one byte per residue (20 amino acids, X, and a separator code
   between sequences). The database is held in memory (one byte per residue
   plus ids). The k-mer index is built over the *queries*, never over the
   database, so the database is only streamed.
2. **Query profiles.** Each query starts as a BLOSUM62 profile (gap open 11,
   extend 1) with a local composition-bias correction: for each position the
   mean score of its residue against the +-20 neighbouring residues is compared
   with the background expectation and the difference is subtracted from that
   profile row (full strength in large searches, half strength in the small
   mode). Low-complexity windows (12 residues, entropy <= 2.2 bits) are
   excluded from seeding only.
3. **Seeding (query index).** For every query position all k-mers whose
   profile score is >= T are enumerated by branch-and-bound and stored in a
   CSR table `k-mer -> global query positions`. Small mode: k = 5, T = 18.
   Large mode: k = 6 and T is chosen in every iteration so that the index
   holds a fixed number of entries per query residue (first pass 1100, or 700
   for the biggest searches; profile passes 1.6x that). Queries are split
   into batches so one index stays below ~1.3-1.5e9 entries (5-6 GB).
4. **Scan.** Every database sequence is streamed once per batch. For each
   k-mer hit the diagonal (in concatenated query coordinates) is looked up in
   a small per-thread hashed diagonal table (branch-free update). Small mode
   extends every hit; large mode requires two hits on the same diagonal
   within 32 residues. A triggered diagonal first gets a cheap fixed-window
   (+-16) score against the query consensus sequence (large mode: must reach
   70 % of the ungapped threshold); survivors get an x-drop ungapped
   extension on the full profile. Segments scoring above the threshold (22
   in small mode; derived from the database size in large mode) become
   candidates; each query keeps its best `nalign` candidates (2000 small /
   5000 large) in a bounded list.
5. **Gapped alignment.** Candidates are scored with striped (Farrar-style)
   16-bit Smith-Waterman, AVX2, against the profile, restricted to the target
   window around the seed diagonal. Bit scores use the BLOSUM62 11/1
   Karlin-Altschul parameters (lambda 0.267, K 0.041). The reported bit score
   is corrected by -log2(target length / 300) - log2(query length / 300), i.e.
   it is the pairwise e-value on a log scale, and e-value = query length x
   database residues x 2^-bits (before the query-length term). In large mode
   a reverse-sequence null is applied: a reported hit is also scored against
   the reversed target window and any excess of that score over the random
   expectation (+8 bits) is subtracted, which removes hits driven by
   composition or repeats rather than homology. For profile inclusion the
   same test is applied with a margin of only +1 bit.
6. **Profile iterations.** Hits with e-value <= 0.01 (at most 400 per query,
   sampled evenly over the ranked list) are re-aligned with a banded
   traceback (retried with a wide band if the narrow band misses the
   Smith-Waterman score), stacked on the query, weighted with Henikoff
   position-based weights and turned into a PSSM with BLOSUM62-derived
   pseudocounts (PSI-BLAST style: alpha = local mean number of distinct
   residues - 1, beta = 10 small / 7 large). In large mode the aligned
   rows are trimmed first (x-drop 25 segmentation, segments below 25 dropped,
   both ends trimmed by the stretch contributing <= 8 score units) so that
   over-extension into unrelated flanking sequence does not enter the
   profile, and low-complexity query columns keep their original scores.
   The next iteration repeats seeding, scan and alignment with the PSSM;
   hits of the previous iteration are always re-scored, so nothing found
   earlier is lost. A query whose included set did not change is converged
   and is not searched again. Small mode runs 5 passes, large mode 3. No new
   pass is started if it could end later than 90 min after start (6 h when
   the database has more than 5e9 residues); the hits of the previous pass
   are then written as they are.
7. **Output.** Per query, hits sorted by corrected bit score, at most 4000,
   e-value <= 10.

Mode selection: query residues x database residues < 3e13 selects the small
mode (the all-against-all domain set); everything larger uses the large mode,
with the seeding depth reduced once the product exceeds 1.2e16 and again
above 6e16.

## Development measurements

dev/mini (200 queries vs 15,177 domains), 8 threads:

| configuration | AUC1 family | superfamily | fold | sens@1%FDR |
|---|---|---|---|---|
| exhaustive Smith-Waterman, no iteration | 0.453 | 0.296 | 0.188 | 0.226 |
| seeded search, 1 pass | 0.451 | 0.293 | 0.186 | 0.228 |
| default (small mode, 5 passes) | about 0.60 | 0.42 | 0.28 | 0.44 |

All 15,177 dev database sequences searched against themselves (same truth
table): AUC1 family 0.617 / superfamily 0.431 / fold 0.299, sensitivity at
1 % FDR 0.32, in 3 min 49 s with 5.6 GB peak RSS (6 passes: 0.618 but lower
sensitivity at 1 % FDR, so 5 passes were kept).

Large mode has no realistic development set, so it was exercised on synthetic
databases built from the development sequences:

- `gen_synth.py`: reversed-domain decoys plus mutated copies of real domains
  with decoy-like flanks, 6,400 two-domain queries against 3 M sequences
  (1.1 G residues): 7.5 min, 7.6 GB peak RSS at 8 threads. 800 queries
  against 12 M sequences (4.4 G residues, beyond 32-bit offsets): 4.4 min,
  7.0 GB. This test exposed profile drift through alignment over-extension
  (in an 800-query subset 15 % of queries collected decoys at e < 1e-3
  without trimming, about 2 % with the chosen trimming, 0.3 % with a
  stricter 12/20 setting that costs more sensitivity), which is why profile
  rows are trimmed in large mode. The test overstates the risk: its decoys
  are exact copies of the flanking sequence.
- `gen_biased.py`: coiled-coil-like, Q/N-rich, G/S-rich, charged and
  hydrophobic segments inserted independently into half of 800 queries and
  30 % of 200 k database sequences. Without masking, bias correction and the
  reverse null, 328 queries collect decoy hits at e < 1e-3 (795 k hits);
  with them 13 queries (16 hits) after one pass and about 20 queries (about
  200 hits) after three.

Extrapolated run times at 8 threads on the development machine (EPYC 7543):
roughly 15-20 min for a 6.7 M sequence database and 30-40 min for 30 M
sequences; memory about database residues + 8 GB. The scan is the dominant
cost (about 25 ns per seed hit including filters).

Things tried and dropped: non-overlapping two-hit seeds (too insensitive),
a stricter window filter, reverse-null with a small margin and full
strength bias correction on the domain set (both lowered AUC1 there),
inclusion thresholds of 1e-3 and 0.1.

## Commands used

```sh
sh search/build.sh
search/run.sh ../dev/mini/queries.faa ../dev/mini/db.faa out.tsv 8
python score_it.py out.tsv            # wrapper around ../score.py score_run
# parameter exploration (key=value overrides after the thread count), e.g.
search/kittiwake_avx2 ../dev/mini/queries.faa ../dev/mini/db.faa out.tsv 8 brute=1 iters=1
search/kittiwake_avx2 ../dev/mini/queries.faa ../dev/mini/db.faa out.tsv 8 iters=6 incE=0.01 bias=0.5
search/kittiwake_avx2 ../dev/mini/queries.faa ../dev/mini/db.faa out.tsv 8 k=6 twohit=1 \
    ungThr=50 epra=1100 eprb=1800 epr=1800 iters=3 beta=7 bias=1 revnull=1 revmargin=8
# all-against-all of the dev database (queries.faa = db.faa)
/usr/bin/time -v search/run.sh mini_all/queries.faa mini_all/db.faa out_all.tsv 8
# scale / drift tests
python gen_synth.py 2700000 300000 6400 synth
/usr/bin/time -v search/run.sh synth/queries.faa synth/db.faa out_synth.tsv 8
python gen_synth.py 11000000 1000000 800 synth12
/usr/bin/time -v search/run.sh synth12/queries.faa synth12/db.faa out_synth12.tsv 8
python gen_biased.py   # biased-segment stress test, run in forced large mode:
KITTIWAKE_MODE=2 search/kittiwake_avx2 biased/queries.faa biased/db.faa out_biased.tsv 8
KITTIWAKE_MODE=2 search/kittiwake_avx2 biased/queries.faa biased/db.faa out_biased.tsv 8 bias=0 revnull=0 mask=0
# fresh-copy check: cp -r search fresh/; rm fresh/search/kittiwake_*; sh fresh/search/build.sh
```

(`gen_synth.py`, `gen_biased.py`, `score_it.py` and the other helper scripts
live in the work directory, outside `search/`. `KITTIWAKE_MODE` only exists
to force the small (1) or large (2) parameter set in tests.)

## References (ideas only, no code reused)

- Altschul et al. 1997, Gapped BLAST and PSI-BLAST (two-hit seeding, PSSM
  construction, pseudocounts).
- Steinegger & Soeding 2017, MMseqs2 (similar-k-mer lists, diagonal filter,
  local composition bias correction).
- Buchfink et al. 2015/2021, DIAMOND (seed-filter-extend at scale).
- Farrar 2007, striped Smith-Waterman.
- Henikoff & Henikoff 1994, position-based sequence weights.
- Karplus et al. 2005, reverse-sequence null models.
- Gonzalez & Pearson 2010, homologous over-extension in iterative searches.
