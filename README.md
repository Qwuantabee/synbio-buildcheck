# synbio-buildcheck

**Catch a DNA sequence that a synthesis vendor will reject — before you pay for it.**

## What this does, in plain English

Ordering a synthetic gene or an oligo pool is not like buying software. You send a sequence, wait, and then find out whether it actually worked. Some designs fail — not because the biology is wrong, but because the *manufacturing* is hard: the sequence has a long run of the same letter, folds back on itself at the start, sits at a strange GC content, or contains a pattern the assembly enzymes cut. Those failures cost weeks of calendar time and a full re-order.

This tool reads a DNA sequence and tells you three things in about a millisecond:

1. **Will the vendor reject it?** A scored 0–100 with the exact base positions of every problem.
2. **Can it be fixed?** A codon optimizer that rewrites the sequence to be manufacturable while producing the *exact same protein*.
3. **How risky is it?** A trained model that predicts the probability of first-pass synthesis success.

## Who this is for

| If you are... | This saves you... |
| :--- | :--- |
| A gene-synthesis customer ordering 50–5,000 constructs | Re-orders and 2–4 week QC round trips |
| A protein engineer optimizing codons for a new host | Hand-tuning GC and restriction sites by eye |
| An NGS/panel designer building oligo pools | Failed pools from complexity that only shows up at synthesis |
| A bioinformatics engineer | Writing the same 12 constraint checks for the fourth time |

## The problem it solves

A codon-optimized gene that maximizes expression and ignores manufacturability gets rejected at synthesis QC. The usual workflow optimizes first and filters afterwards — which throws away most of the search space, because the highest-CAI sequence is often the least manufacturable. This tool inverts that: **constraints are checked exactly, and the optimizer searches inside the feasible set.**

![Buildability score by construct](figures/buildability-by-gene.png)

Each bar is a real construct from the benchmark set. Green passed the scanner cleanly; yellow had warnings; red contains at least one hard failure. In the shipped benchmark set of 20 constructs, **8 hard-fail, 8 warn, 4 pass** — which is roughly what a real incoming order book looks like before anyone has checked it.

## What actually trips

Not all constraints fail equally often. Across the benchmark set:

![Which synthesis constraints actually trip](figures/violation-classes.png)

| Constraint | Threshold | Severity | Occurrences in benchmark |
| :--- | :--- | :--- | ---: |
| 50 bp GC window | < 35% or > 65% | Warning | 385 |
| Direct repeat | ≥ 10 bp repeated | Warning | 221 |
| Poly-A/T tract | ≥ 5 consecutive | Warning | 24 |
| Tandem repeat | 3–9 bp unit, ≥ 3 copies | Warning | 22 |
| Homopolymer run | ≥ 10 bp / ≥ 14 bp | Warn / **Fail** | — |
| Type IIS site (BsaI/BsmBI/SapI) | present | **Fail** | 4 |
| 5′ hairpin ΔG (first 48 bp) | < −8.0 kcal/mol | **Fail** | — |
| CcdB homology seed | present | **Fail** | — |

The GC-window check dominates, and that is the useful finding: most real-world rejection risk lives in composition windows and repeats, not in the exotic motifs people worry about. It is also the class most easily fixed by re-optimization.

## The optimizer actually works

A naive translation (always take the first codon in each amino-acid family) versus the beam-search optimizer, measured per host:

![CAI by host](figures/cai-by-host.png)

| Host | Naive CAI | Optimized CAI | Lift |
| :--- | ---: | ---: | ---: |
| *E. coli* K12 | 0.745 | **0.956** | +0.211 |
| *S. cerevisiae* | 0.861 | 0.882 | +0.021 |
| *H. sapiens* | 0.613 | **0.964** | +0.351 |

The human table gains most because its optimal codons differ sharply from the *E. coli* defaults a naive translator would stumble into. Amino-acid identity is **100%** — asserted in code and covered by tests for five proteins across three hosts.

## It is fast, and here is why

The obvious implementation re-scores the entire DNA prefix on every codon extension, which is O(n²) in protein length. Carrying the objective incrementally (running CAI log-sum, homopolymer run, rolling 50 bp GC window) makes each extension O(1):

![Optimizer runtime scaling](figures/optimizer-scaling.png)

| Protein length | Original | Current | Speedup |
| ---: | ---: | ---: | ---: |
| 100 aa | 211 ms | 32 ms | 6.6× |
| 300 aa | 2.01 s | 114 ms | 17.6× |
| 500 aa | 5.65 s | 178 ms | 31.7× |
| 800 aa | 14.77 s | 308 ms | **48×** |

**Both columns are timed on the same machine, same input, by
`scripts/benchmark_optimizer_original.py`**, which reproduces the original
rebuild-and-rescore implementation so the comparison is reproducible rather than asserted.

Output differs from the original at the codon level: the incremental objective scores a rolling
50 bp GC window while the original rescanned the whole prefix, so ties break differently.
Amino-acid identity is preserved in both, and CAI is statistically equivalent
(0.96806 vs 0.96797 at 300 aa; 0.96821 vs 0.96817 at 800 aa) — the current version is
marginally *better*, not identical. This matters because a real gene-design sweep runs
thousands of candidates, not one.

## The classifier is honestly calibrated

![Classifier ROC](figures/classifier-roc.png)

| Metric | Value |
| :--- | ---: |
| Training AUC | 0.856 |
| **Validation AUC (held-out 25%)** | **0.718** |
| Features | 24 |
| Label noise injected | 8% |

That train/validation gap is deliberate and reported on purpose. An unregularised version posts `train_auc 0.9999` against `val_auc 0.71` — it memorises the noise. Shallow trees, a leaf-size floor, L2 and early stopping bring the gap down to a defensible 0.14. With 8% label noise, ~0.72 is close to the honest ceiling; a model claiming 0.99 on this data is lying to you.

## Architecture

```mermaid
flowchart LR
    A[Protein or wild-type CDS] --> B[optimizer.py<br/>beam search, w=32]
    B --> C[biophysical.py<br/>exact constraint scan]
    C -->|PASS / COMPLEX| D[BuildReport<br/>score + coordinates]
    C -->|FAIL| B
    D --> E[ml_scorer.py<br/>24 features → P(success)]
    D --> F[FastAPI /v1/score<br/>/v1/optimize]
    D --> G[Typer CLI<br/>score / optimize / train]
```

The back-edge from QC to optimizer is the point of the design.

## Quickstart

```bash
pip install -e ".[dev]"

# Score every sequence in a FASTA (exit 1 if any construct hard-fails)
buildcheck score --fasta data/genes.fasta

# Optimize a protein, preserving 100% amino-acid identity
buildcheck optimize --protein MKTAYIAKQRQISFVKSHFSRQ --host ecoli --out out.fa

# Train and use the success classifier
buildcheck train --data data/benchmark.csv --model data/model.joblib --generate
buildcheck predict --fasta data/eval.fasta --model data/model.joblib
```

## Reproducing every number here

```bash
python scripts/generate_benchmark_data.py --out data   # seed=42, offline, <2 s
python scripts/make_figures.py                         # regenerates figures/
python -m pytest -q --cov=src --cov-report=term-missing
```

| Claim | Source |
| :--- | :--- |
| 20 constructs, 8/8/4 split | `buildcheck score --fasta data/genes.fasta --json` |
| CAI lift per host | `scripts/make_figures.py` console output |
| 48× optimizer speedup | `python scripts/benchmark_optimizer_original.py` |
| Val AUC 0.718 | `buildcheck train` output |
| 93% test coverage, 81 tests | `pytest --cov=src` |

## Conclusions

**What this demonstrates.** Exact biophysical constraints (real nearest-neighbour thermodynamics, not GC-count proxies), a multi-objective search that respects those constraints rather than filtering after the fact, and a classifier whose reported accuracy is the held-out number rather than the training number.

**What it is honest about.** The classifier is a risk *ranking* tool, not an oracle — 0.72 AUC with 8% noise means it separates risky from safe constructs, not that it predicts any single outcome. The thermodynamic parameters are the standard published set; if your vendor uses different salt conditions, the hairpin threshold should be recalibrated.

**What would come next.** Vendor-specific failure models (each synthesizer has its own QC rules), a proper calibrated probability output rather than raw tree votes, and support for pooled oligo libraries where cross-library complexity matters as much as per-sequence complexity.

## Limits

- Hairpin ΔG uses the SantaLucia 1998 unified parameter set at 37 °C; other salt/temperature regimes need a different table.
- The classifier trains on synthetic labels derived from the same biophysical rules it is scored against — expect real-world AUC to differ from 0.72 until retrained on your vendor's actual accept/reject history.
- Restriction-site detection covers BsaI, BsmBI, SapI plus caller-supplied sites; add your own assembly enzyme to the list.

## License

MIT
