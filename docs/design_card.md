# Design card: kittiwake (homology)

> Algorithmic similarity and reference-relative distinctiveness only. Scores depend on the ontology version and the named reference library; they are not percentages, not evidence of code copying or of access to source code, and an unexplained component is not evidence of novelty. draft ontology, not reviewed by a domain expert

## Resemblance (method level)

| Reference | S at method level | Share of components explained alone |
|---|---|---|
| mmseqs-gpu | 0.354 | 0.274 |
| diamond-ultra | 0.367 | 0.345 |
| mmseqs | 0.523 | 0.488 |
| mmseqs-s75 | 0.494 | 0.488 |
| last | 0.253 | 0.190 |
| diamond-fast | 0.339 | 0.310 |
| blastp | 0.573 | 0.583 |

blastp explains the largest share of this tool's components alone (0.583).

## Outside the library

RUS is 0.190: the slot-weighted share of this tool's components whose method no reference tool uses.

Counting the 3 unmapped items as explained gives RUS 0.156; counting them as unexplained gives 0.312.

The reference tools score 0.000 to 0.312 against each other; this tool is within that range. Leave-one-out RUS of each reference, scored against the other references: mmseqs-gpu 0.083, diamond-ultra 0.000, mmseqs 0.000, mmseqs-s75 0.000, last 0.250, diamond-fast 0.000, blastp 0.312. Each reference is scored against the other 6 references and this tool against all 7, so the two numbers are not on equal terms.

By prior-art tier: published_in_field 0.190, related_in_field 0.000, textbook 0.000, none_recorded 0.000. The tier none_recorded means that the prior-art file records no earlier use; it is not evidence that none exists.

Components that no reference tool explains:

| Slot | Concept | Prior-art tier | Basis | Evidence |
|---|---|---|---|---|
| scoring_system | `scoring_system/profile_scoring/position_specific_score_matrix/iterated_alignment_pssm` | published_in_field | PSI-BLAST combines significant alignments into a position-specific score matrix (abstract), Gribskov et al. introduced profile analysis (abstract), MMseqs2 and MMseqs2-GPU build and align with profiles, and CS-BLAST derives context-specific profiles from a window around each query residue (abstract). | kittiwake.cpp:1459-1459; kittiwake.cpp:411-414; kittiwake.cpp:422-425; kittiwake.cpp:467-467; kittiwake.cpp:468-468; kittiwake.cpp:469-469 |
| search_strategy | `search_strategy/pass_structure/iterative_profile_search/unlisted` | published_in_field | PSI-BLAST, JackHMMER and HHblits iterate profile searches (abstracts), MMseqs2 iterates with profiles built from earlier results (full text), and a review covers profile-profile methods (abstract). | kittiwake.cpp:1227-1235; kittiwake.cpp:1296-1299; kittiwake.cpp:1422-1426; kittiwake.cpp:1459-1459; kittiwake.cpp:1424-1426 |

## Not measured

Design choices with no ontology term. They are in neither the numerator nor the denominator of RUS:

| Slot | Description | Reason |
|---|---|---|
| statistics | Fixed compiled lambda and K convert gapped raw scores to bits and E-values without fitting parameters during the search. | No family/method fits literally on the supplied evidence: extreme_value_parameters is the relevant family, but tabulated_gapped_parameters requires stored tables fitted beforehand for named matrix/gap pairs, and the extraction establishes only fixed constants without their provenance. Parameters are neither computed for the scheme, empirically fitted, nor predicted. E-values are reported, excluding score_threshold_without_significance. |
| statistics | Logarithmic query and target length penalties adjust bitscores and the search-space term used to calculate E-values. | No family/method fits: effective_length_correction requires reducing sequence lengths by expected alignment length before computing search space, whereas this method subtracts logarithmic length penalties from scores and the search-space term. The presence of a length adjustment alone does not establish finite-size correction as defined. |
| scoring_system | Large mode subtracts excess scores against a reversed target window from ranking and profile-admission scores, with distinct margins for the two uses. | No family/method fits: this is a post-alignment score correction, not composition-based rescaling of a substitution matrix or its statistical parameters. Although it affects significance through the adjusted score, one reversed-window score is not an empirical fit of null-distribution parameters. It is recorded once in scoring_system to avoid double counting its ranking and significance roles. |

Slots in which the mapping found no component: statistics.

This card does not measure the effect of any component on benchmark results.

## Provenance

- Extractor: gpt-6-astra, prompt version extraction_v2, 217 anchors checked against the source.
- Mapper: gpt-6-astra, prompt version mapping_v2.
- Ontology: ontology_v1.yaml, version 1, sha256 ab7e79d3de0d.
- Reference library: homology_sota_v1 (mmseqs-gpu, diamond-ultra, mmseqs, mmseqs-s75, last, diamond-fast, blastp).
- Prior-art file: prior_art_v1.yaml, version 1, status draft.
