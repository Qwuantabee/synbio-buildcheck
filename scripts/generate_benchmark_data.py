"""Generate deterministic synthetic benchmark data for synbio-buildcheck.

Writes, under `--out`:
  genes.fasta         20 protein-coding genes (clean + deliberately hazardous)
  proteins.fasta      the matching protein sequences
  benchmark.csv       2,000 labeled sequences for classifier training
  eval.fasta          a small held-out scoring set

Everything is seeded (default 42) and requires no network access.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Imported after the sys.path bootstrap so the script runs from a source checkout
# without requiring `pip install -e .`.
from synbio_buildcheck.biophysical import score_gene  # noqa: E402
from synbio_buildcheck.ml_scorer import FEATURE_NAMES, extract_features  # noqa: E402
from synbio_buildcheck.optimizer import CODON_TABLE, optimize_codons  # noqa: E402

BASES = np.array(list("ACGT"))


def _weighted_seq(rng: np.random.Generator, length: int, gc: float) -> str:
    probs = np.array([(1 - gc) / 2, (1 - gc) / 2, gc / 2, gc / 2])
    return "".join(rng.choice(BASES, size=length, p=probs))


def _protein_seq(rng: np.random.Generator, length: int) -> str:
    aas = [a for a in CODON_TABLE if a != "*"]
    weights = np.array([len(CODON_TABLE[a]) for a in aas], dtype=float)
    weights /= weights.sum()
    return "".join(rng.choice(aas, size=length, p=weights))


def _wrap(seq: str, width: int = 70) -> str:
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))


def _write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    with path.open("w") as fh:
        for name, seq in records:
            fh.write(f">{name}\n{_wrap(seq)}\n")


def _synthetic_label(rng: np.random.Generator, feats: np.ndarray) -> int:
    """Realistic noisy label from true hazards."""
    import math

    gc, gc_min, gc_max = feats[0], feats[1], feats[2]
    max_hp, hairpin, sites = feats[4], feats[8], feats[20]
    logit = 2.5
    logit -= 6.0 * max(0.0, abs(gc - 0.5) - 0.12)
    logit -= 5.0 * max(0.0, 0.35 - gc_min)
    logit -= 5.0 * max(0.0, gc_max - 0.65)
    logit -= 0.55 * max(0.0, max_hp - 7.0)
    logit -= 0.30 * max(0.0, -hairpin - 5.0)
    logit -= 1.2 * sites
    p = 1.0 / (1.0 + math.exp(-logit))
    label = 1 if rng.random() < p else 0
    if rng.random() < 0.08:
        label = 1 - label
    return label


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data", type=Path)
    ap.add_argument("--rows", default=2000, type=int)
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # --- genes.fasta: 20 genes, mix of clean and hazardous --------------------------
    genes: list[tuple[str, str]] = []
    proteins: list[tuple[str, str]] = []
    n_clean = n_complex = n_fail = 0

    for idx in range(20):
        n_aa = int(rng.integers(80, 240))
        protein = _protein_seq(rng, n_aa)
        result = optimize_codons(protein, host="ecoli")
        dna = result.dna
        report = score_gene(dna)

        if idx % 5 == 1:
            # Inject a hard homopolymer failure
            pos = len(dna) // 2
            dna = dna[:pos] + "A" * 15 + dna[pos + 15 :]
        elif idx % 5 == 3:
            # Inject a Type IIS site
            pos = len(dna) // 2
            dna = dna[:pos] + "GGTCTC" + dna[pos + 6 :]
        elif idx % 5 == 4:
            # Push GC very low to trigger window warnings
            dna = dna[:60] + "ATATATATATATATATATATATATATATATATATATATATATATATATATATAT" + dna[112:]

        report = score_gene(dna)
        name = f"GENE_{idx:03d}"
        genes.append((name, dna))
        proteins.append((name, protein))
        if report.severity.value == "pass":
            n_clean += 1
        elif report.severity.value == "complex":
            n_complex += 1
        else:
            n_fail += 1

    _write_fasta(out / "genes.fasta", genes)
    _write_fasta(out / "proteins.fasta", proteins)

    # --- benchmark.csv: labeled feature matrix --------------------------------------
    rows = []
    for _ in range(args.rows):
        length = int(rng.integers(120, 900))
        gc_target = float(rng.uniform(0.30, 0.70))
        seq = _weighted_seq(rng, length, gc_target)
        roll = rng.random()
        if roll < 0.20:
            run_len = int(rng.integers(8, 16))
            pos = int(rng.integers(0, max(1, length - run_len)))
            ch = str(rng.choice(BASES))
            seq = seq[:pos] + ch * run_len + seq[pos + run_len :]
        elif roll < 0.30:
            site = "GGTCTC"
            pos = int(rng.integers(0, max(1, length - len(site))))
            seq = seq[:pos] + site + seq[pos + len(site) :]

        feats = extract_features(seq)
        label = _synthetic_label(rng, feats)
        row = {name: float(feats[i]) for i, name in enumerate(FEATURE_NAMES)}
        row["label"] = label
        rows.append(row)

    import csv

    with (out / "benchmark.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[*FEATURE_NAMES, "label"])
        writer.writeheader()
        writer.writerows(rows)

    # --- eval.fasta: small held-out scoring set -------------------------------------
    eval_records = []
    for i in range(8):
        length = int(rng.integers(150, 400))
        seq = _weighted_seq(rng, length, float(rng.uniform(0.35, 0.65)))
        eval_records.append((f"EVAL_{i:02d}", seq))
    _write_fasta(out / "eval.fasta", eval_records)

    pos_rate = sum(r["label"] for r in rows) / len(rows)
    print(
        f"Wrote {out}/genes.fasta ({len(genes)} genes: "
        f"{n_clean} pass, {n_complex} complex, {n_fail} fail), "
        f"{out}/proteins.fasta, {out}/benchmark.csv ({len(rows)} rows, "
        f"{pos_rate:.1%} positive), {out}/eval.fasta ({len(eval_records)} records)"
    )


if __name__ == "__main__":
    main()
