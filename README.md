# synbio-buildcheck

Biophysical manufacturability scoring, constraint-aware codon optimization, and held-out risk classification for coding sequences prior to commercial ordering.

## Overview

Commercial sequence assembly rejects constructs for manufacturing constraints—local GC extremes, direct and tandem repeats, long homopolymer tracts, Type IIS recognition sites, and stable 5′ secondary structure—even when the encoded protein is unchanged. Optimizing codon usage first and screening manufacturability afterward discards feasible synonymous designs whenever high-CAI codons introduce repeats or GC excursions.

`synbio-buildcheck` integrates exact constraint checks directly into a beam-search codon optimizer and pairs the scanner with a regularized gradient-boosted risk classifier, a Typer CLI, and a FastAPI service. All figures and summary numbers below are generated deterministically (`seed=42`) from the repository's shipped 20-construct FASTA benchmark (`data/genes.fasta`) and synthetic 2,000-construct training set (`data/benchmark.csv`).

## Construct Manufacturability Screening

Each coding sequence is scored on a `0–100` scale and assigned a severity class (`pass`, `complex`, or `fail`) with exact base-pair coordinates for every triggered rule. Across the 20 constructs in `data/genes.fasta`, **4 pass**, **8 carry complex warnings**, and **8 hard-fail**.

![Buildability score by construct](figures/buildability-by-gene.png)

Across those 20 constructs, the scanner records **663 total constraint events**. Sliding-window GC excursions (`385` events: `373` low-GC windows `< 35%` across `8/20` constructs and `12` high-GC windows `> 65%` in `1/20`) and direct repeats (`221` events across `11/20` constructs) account for `91.4%` of event volume, while the `8` hard-failing constructs are driven by `≥ 14 bp` homopolymer runs (`4` events in `4/20` constructs) and Type IIS sites (`4` events in `4/20` constructs).

![Constraint violations by class and severity](figures/violation-classes.png)

| Constraint | Threshold | Severity | Events in Benchmark | Constructs Affected |
| :--- | :--- | :--- | ---: | ---: |
| 50 bp GC window (low) | `< 35%` | Complex warning | 373 | 8 / 20 |
| Direct repeat | `≥ 10 bp` repeated | Complex warning | 221 | 11 / 20 |
| Poly-A/T tract | `≥ 5 bp` consecutive | Complex warning | 24 | 15 / 20 |
| Short tandem repeat | `3–9 bp` unit, `≥ 3` copies | Complex warning | 22 | 14 / 20 |
| 50 bp GC window (high) | `> 65%` | Complex warning | 12 | 1 / 20 |
| Homopolymer run | `≥ 10 bp` / `≥ 14 bp` | Warn / **Hard fail** | 4 (hard) | 4 / 20 |
| Type IIS site (`BsaI`/`BsmBI`/`SapI`) | present | **Hard fail** | 4 | 4 / 20 |
| *E. coli* σ70 −10 motif | present | Complex warning | 3 | 2 / 20 |
| 5′ hairpin ΔG (first 48 bp) | `< −8.0 kcal/mol` | **Hard fail** | 0 | 0 / 20 |
| CcdB homology seed | present | **Hard fail** | 0 | 0 / 20 |

## Constraint-Aware Codon Optimization

Rather than filtering after optimization, `synbio_buildcheck.optimizer` runs beam search (`beam_width=32`) over synonymous codons while jointly penalizing homopolymer runs, local GC deviations, and forbidden sites. Measured on the 78 aa (`234 nt`) benchmark protein against a naive first-codon baseline:

![Codon Adaptation Index gain across expression hosts](figures/cai-by-host.png)

| Host | Naive CAI | Optimized CAI | Gain | Amino-Acid Identity |
| :--- | ---: | ---: | ---: | :---: |
| *E. coli* K-12 | 0.745 | 0.956 | +0.211 | 100% |
| *S. cerevisiae* | 0.861 | 0.882 | +0.021 | 100% |
| *H. sapiens* | 0.613 | 0.964 | +0.351 | 100% |

Amino-acid identity is asserted in code and verified by unit tests across five proteins and all three host codon tables.

## Incremental Beam-Search Scaling

Re-scoring the full DNA prefix on every codon extension scales as `O(n²)` in protein length. Carrying incremental beam state—running CAI log-sum, active homopolymer run length, and a rolling 50 bp GC window—reduces each extension step to `O(1)` (`O(n)` overall).

Both implementations are timed on identical synthetic proteins (*E. coli*, `beam_width=32`) by `scripts/benchmark_optimizer_original.py` and `scripts/make_figures.py`. Log-log slopes confirm the asymptotic shift (`~2.09` prefix-rebuild vs. `~1.15` incremental state), reaching roughly **45–48×** speedup at `800 aa` (`~15–21 s` down to `~308–452 ms`, depending on host load).

![Codon optimizer runtime scaling](figures/optimizer-scaling.png)

| Protein Length | Prefix Rebuild (Original) | Incremental State (Current) | Measured Speedup |
| ---: | ---: | ---: | ---: |
| 100 aa | 211 ms | 32 ms | 6.6× |
| 300 aa | 2.01 s | 114 ms | 17.6× |
| 500 aa | 5.65 s | 178 ms | 31.7× |
| 800 aa | 14.77 s | 308 ms | 48× |

*Table values are from a quiet single-run capture of `scripts/benchmark_optimizer_original.py`; the figure above plots live matched timings from `scripts/make_figures.py`. Because the incremental objective evaluates a rolling 50 bp GC window rather than re-scanning the entire prefix, codon-level tie-breaking differs slightly while preserving 100% amino-acid identity and statistically equivalent CAI (`0.96806` vs. `0.96797` at `300 aa`; `0.96821` vs. `0.96817` at `800 aa`).*

## Risk Classification and Cross-Seed Stability

`synbio_buildcheck.ml_scorer` trains a regularized `HistGradientBoostingClassifier` over 24 biophysical sequence features on `n = 2,000` synthetic constructs with `8%` injected label noise (`75% / 25%` stratified train/validation split). Regularization (`max_depth`, minimum leaf count, L2 penalty, and early stopping) constrains overfitting relative to an unregularized tree ensemble (`train AUC 0.9999` vs. `val AUC ~0.71`).

Because a single split has noticeable sampling variance at `n = 500` validation constructs, `scripts/seed_sweep.py` repeats the full data-generation and training pipeline across `20` independent seeds (`0–19`):

![Classifier ROC and 20-seed stability](figures/classifier-roc.png)

| Evaluation | Metric | Value |
| :--- | :--- | ---: |
| Shipped split (`seed=42`, `data/benchmark.csv`) | Training AUC (`n=1,500`) | 0.856 |
| Shipped split (`seed=42`, `data/benchmark.csv`) | Held-out Validation AUC (`n=500`) | 0.718 |
| 20-seed sweep (`scripts/seed_sweep.py`, `seeds 0–19`) | Training AUC (mean ± SD) | 0.828 ± 0.024 |
| 20-seed sweep (`scripts/seed_sweep.py`, `seeds 0–19`) | Held-out Validation AUC (mean ± SD) | 0.753 ± 0.022 |
| 20-seed sweep (`scripts/seed_sweep.py`, `seeds 0–19`) | Held-out Validation AUC range / 95% interval | 0.702–0.793 (`[0.713, 0.792]`) |

The shipped `seed=42` split (`0.718`) falls near the lower tail of the 20-seed validation distribution (`mean 0.753`, `median 0.750`).

## Architecture

```mermaid
flowchart LR
    A[Protein or CDS] --> B[optimizer.py<br/>incremental beam search, w=32]
    B --> C[biophysical.py<br/>exact constraint scanner]
    C -->|PASS / COMPLEX| D[BuildReport<br/>score + coordinates]
    C -->|FAIL| B
    D --> E[ml_scorer.py<br/>24 features -> P(success)]
    D --> F[FastAPI /v1/score<br/>/v1/optimize]
    D --> G[Typer CLI<br/>score / optimize / train]
```

## Quickstart

```bash
pip install -e ".[dev]"

# Score all constructs in a FASTA (exits 1 if any construct hard-fails)
buildcheck score --fasta data/genes.fasta

# Optimize a protein sequence while preserving 100% amino-acid identity
buildcheck optimize --protein MKTAYIAKQRQISFVKSHFSRQ --host ecoli --out out.fa

# Train and run the risk classifier
buildcheck train --data data/benchmark.csv --model data/model.joblib --generate
buildcheck predict --fasta data/eval.fasta --model data/model.joblib
```

## Reproducibility

```bash
# Regenerate deterministic benchmark FASTA and training CSV (seed=42)
python scripts/generate_benchmark_data.py --out data

# Regenerate all five 300 DPI figures in figures/
python scripts/make_figures.py

# Re-run matched-input optimizer benchmark (prefix rebuild vs. incremental state)
python scripts/benchmark_optimizer_original.py

# Re-run 20-seed classifier AUC sweep (writes out/seed_sweep.json)
PYTHONPATH=src python scripts/seed_sweep.py

# Run test suite with coverage (81 tests, 93% coverage)
python -m pytest -q --cov=src --cov-report=term-missing
```

## Scope and Limitations

- **Thermodynamic parameter regime.** 5′ hairpin ΔG uses the SantaLucia (1998) unified nearest-neighbor set at 37 °C; different ionic strengths or temperatures require recalibrating the parameter table and threshold.
- **Synthetic classifier labels.** The shipped classifier trains on synthetic labels generated from biophysical difficulty rules with `8%` label noise rather than vendor acceptance logs; real-world discrimination and probability calibration require retraining on empirical order outcomes.
- **Default restriction panel.** Built-in Type IIS detection covers `BsaI`, `BsmBI`, and `SapI`, with caller-supplied motifs supported via configuration.
- **Per-construct scope.** Constraints are evaluated per sequence; pooled oligo library design additionally requires cross-sequence complementarity and complexity checks.

## License

MIT
