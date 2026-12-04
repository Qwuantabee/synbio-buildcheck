# synbio-buildcheck

**A synthesis-aware sequence gate: score a DNA construct for manufacturability *before* you order it, then re-optimize within the feasible set instead of filtering after the fact.**

Ordering a gene and having it come back rejected is expensive in both money and calendar time. The failure modes are well known — extreme GC windows, homopolymer runs, hairpins at the 5' end, internal restriction sites, low-complexity repeats — but they are usually checked by hand, late, and inconsistently. This package makes them a scored, testable gate with fixed thresholds, and pairs it with a codon optimizer that searches *inside* those constraints.

Two design decisions matter more than the feature list:

1. **Constraints are checked exactly, not heuristically.** Hairpin free energy comes from real nearest-neighbour stacking parameters (SantaLucia 1998), not a GC-count proxy. A GC-window violation reports the exact base coordinates so you can point at the offending region in a gene editor.
2. **The optimizer runs after the gate, not before.** Maximizing CAI first and filtering afterwards throws away most of the search space. Searching for high-CAI sequences that are *already* manufacturable produces constructs that survive QC.

## Architecture

```mermaid
flowchart LR
    A[Protein or wild-type CDS] --> B[optimizer.py<br/>beam search, w=32]
    B --> C[biophysical.py<br/>exact constraint scan]
    C -->|PASS / COMPLEX| D[BuildReport<br/>score + coordinates]
    C -->|FAIL| B
    D --> E[ml_scorer.py<br/>24 features -> P(success)]
    D --> F[FastAPI /v1/score<br/>/v1/optimize]
    D --> G[Typer CLI<br/>buildcheck score/optimize/train]
```

The back-edge from `biophysical` to `optimizer` is the point: a construct that fails is re-optimized with the offending constraint enforced, rather than handed back to a human.

## Constraint reference

| Check | Threshold | Severity |
| :--- | :--- | :--- |
| Global GC | outside 25–65% | COMPLEX |
| 50 bp window GC | < 35% or > 65% | COMPLEX (per window) |
| Homopolymer run | ≥ 10 bp / ≥ 14 bp | COMPLEX / **FAIL** |
| Direct repeat | ≥ 10 bp repeated | COMPLEX |
| Tandem repeat | 3–9 bp unit, ≥ 3 copies | COMPLEX |
| 5′ hairpin ΔG (first 48 bp) | < −8.0 kcal/mol | **FAIL** (warn at −6.0) |
| Type IIS site (BsaI/BsmBI/SapI) | present | **FAIL** |
| Shine–Dalgarno / σ70 motifs | present | COMPLEX |
| CcdB homology seed | present | **FAIL** |

ΔG values use the unified DNA/DNA nearest-neighbour parameter set from SantaLucia (1998) *PNAS* 95:1460–1465, with a loop-length penalty term for hairpins.

## CLI

```bash
# Score every sequence in a FASTA file (exit 1 if any sequence FAILs)
buildcheck score --fasta data/genes.fasta

# Machine-readable output
buildcheck score --fasta data/genes.fasta --json

# Optimize a protein for a host, preserving 100% amino-acid identity
buildcheck optimize --protein MKTAYIAKQRQISFVKSHFSRQ --host ecoli --out out.fa

# Optimize from an existing CDS instead of a protein string
buildcheck optimize --cds wildtype.fa --host human --out out.fa

# Train the buildability classifier on generated benchmark data
buildcheck train --data data/benchmark.csv --model data/model.joblib --generate

# Predict success probability with per-feature attributions
buildcheck predict --fasta data/eval.fasta --model data/model.joblib
```

## Benchmark

Generated deterministically with `python scripts/generate_benchmark_data.py --out data` (`seed=42`): 20 genes, 2,000 labeled training sequences, 8 held-out scoring records. No network access, no reference genomes, full regeneration in under two seconds.

| Metric | Measured |
| :--- | ---: |
| Genes scored (`data/genes.fasta`) | 20 |
| Clean constructions (severity `pass`) | 4 |
| Constructions with warnings (`complex`) | 8 |
| Constructions with hard failures (`fail`) | 8 |
| Classifier train / validation AUC | 0.856 / 0.718 |
| Optimizer amino-acid identity | 100% (asserted in code and tests) |
| Optimizer runtime, 800 aa protein | 0.30 s |

### Optimizer: why it is fast

The beam carries its objective incrementally — running CAI log-sum, homopolymer run, and a rolling 50 bp GC window — so each codon extension is O(1). Rebuilding and re-scoring the whole prefix (the obvious implementation) is O(n²) in protein length and took **13.65 s** on an 800 aa protein; the incremental form takes **0.302 s**, a **45×** speedup with identical CAI (0.968) and a byte-identical DNA string.

### Classifier: why it is regularised

An unregularised histogram gradient-boosting model memorises the injected label noise and reports `train_auc 0.9999` against `val_auc 0.71`. That gap is a defect, not a result: shallow trees (`max_depth=3`), a leaf-size floor, L2 regularisation and early stopping bring it to `0.856 / 0.718`, which is the honest signal ceiling for 8% label noise.

Reproduce with:

```bash
python scripts/generate_benchmark_data.py --out data
python -m pytest -q --cov=src --cov-report=term-missing
buildcheck train --data data/benchmark.csv --model data/model.joblib
```

## Why this shape

The 24-feature vector exists to answer a different question than the rule engine: *given everything we can measure about this sequence, what is the probability it builds on the first attempt?* A rule engine tells you **why** a specific construct fails; the classifier tells you **how risky** a sequence is before you look for the specific reason. Keeping both means a design review starts from a risk number and drills into coordinates only when needed.

## Install

```bash
pip install -e ".[dev]"
```

Requires Python 3.11+. Tested against numpy 2.x, scikit-learn 1.9, FastAPI 0.163, Typer 0.29.

## License

MIT
