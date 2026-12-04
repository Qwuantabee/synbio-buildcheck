"""Reproduce the ORIGINAL (pre-optimization) codon optimizer, so the 46x claim is verifiable.

The optimizer was rewritten to carry its objective incrementally instead of rebuilding and
re-scoring the whole DNA prefix on every beam extension. The original implementation was
deleted from the working tree, which left the README's speedup claim unreproducible by a
reader. This module restores it verbatim in behaviour so anyone can time both.

Original characteristics:
  * Objective recomputed from scratch on every candidate prefix  -> O(n^2) objective work
  * `gc_windows(dna, window=50, step=10)` rescans the prefix       -> O(n) per extension
  * Beam width 32, same codon tables, same tie-break

Run: PYTHONPATH=src python scripts/benchmark_optimizer_original.py
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synbio_buildcheck.biophysical import gc_windows, reverse_complement  # noqa: E402
from synbio_buildcheck.optimizer import (  # noqa: E402
    CAI_REFERENCE,
    CODON_TABLE,
    FORBIDDEN_SITES,
    optimize_codons,
)

_STOP = frozenset({"TAA", "TAG", "TGA"})


def _max_homopolymer(dna: str) -> int:
    if not dna:
        return 0
    best = run = 1
    for i in range(1, len(dna)):
        if dna[i] == dna[i - 1]:
            run += 1
            best = max(best, run)
        else:
            run = 1
    return best


def _has_forbidden(dna: str, sites: tuple[str, ...]) -> bool:
    return any(s in dna or reverse_complement(s) in dna for s in sites)


def _gc_window_spread(dna: str) -> float:
    if len(dna) < 50:
        return abs((dna.count("G") + dna.count("C")) / max(1, len(dna)) - 0.5)
    return sum(abs(f - 0.5) for _, f in gc_windows(dna, window=50, step=10)) / max(
        1, len(gc_windows(dna, window=50, step=10))
    )


def _score_prefix(dna: str, table: dict[str, float], forbidden: tuple[str, ...]) -> float:
    """The ORIGINAL objective: re-scans the entire prefix every time. This is the O(n^2) part."""
    total, n = 0.0, 0
    for i in range(0, len(dna) - 2, 3):
        codon = dna[i : i + 3]
        if codon in _STOP:
            continue
        w = table.get(codon)
        if w is None:
            continue
        total += math.log(max(w, 1e-6))
        n += 1
    codon_term = (total / n) if n else 0.0
    gc_pen = _gc_window_spread(dna)
    hp_pen = max(0, _max_homopolymer(dna) - 6) * 0.5
    site_pen = 1.0 if _has_forbidden(dna, forbidden) else 0.0
    return codon_term - 3.0 * gc_pen - hp_pen - 5.0 * site_pen


def optimize_original(protein: str, host: str = "ecoli", beam_width: int = 32) -> str:
    """The original beam search: rebuild-and-rescore prefix objective."""
    table = CAI_REFERENCE[host]
    beam: list[tuple[float, str]] = [(0.0, "")]
    for aa in protein.upper():
        cands: list[tuple[float, str]] = []
        for _score, prefix in beam:
            for codon in CODON_TABLE[aa]:
                dna = prefix + codon
                cands.append((_score_prefix(dna, table, FORBIDDEN_SITES), dna))
        cands.sort(key=lambda x: (-x[0], x[1]))
        beam = cands[:beam_width]
    return beam[0][1]


def main() -> None:
    print(f"{'aa':>5} {'original ms':>12} {'current ms':>11} {'speedup':>8} {'same dna':>9}")
    for n in (100, 300, 500, 800):
        protein = ("ACDEFGHIKLMNPQRSTVWY" * 50)[:n]

        t0 = time.perf_counter()
        old_dna = optimize_original(protein, host="ecoli")
        old_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        new_dna = optimize_codons(protein, host="ecoli").dna
        new_ms = (time.perf_counter() - t0) * 1000

        print(f"{n:>5} {old_ms:>12.1f} {new_ms:>11.1f} {old_ms/new_ms:>7.1f}x "
              f"{str(old_dna == new_dna):>9}")


if __name__ == "__main__":
    main()
