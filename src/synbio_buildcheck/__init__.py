"""synbio-buildcheck: synthesis manufacturability scoring and codon optimization."""

from __future__ import annotations

from .biophysical import BuildReport, Severity, Violation, score_gene
from .optimizer import CAI_REFERENCE, optimize_codons

__all__ = [
    "BuildReport",
    "Severity",
    "Violation",
    "score_gene",
    "optimize_codons",
    "CAI_REFERENCE",
    "optimize_gene",
]

__version__ = "0.1.0"


def optimize_gene(protein: str, host: str = "ecoli") -> str:
    """Convenience entrypoint: optimize a protein sequence to DNA for `host`."""
    return optimize_codons(protein, host=host).dna
