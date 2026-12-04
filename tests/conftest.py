"""Shared pytest fixtures and sequence builders.

The package must be importable without installing it, and several test modules need
a "clean" sequence that is genuinely free of the hazards the scanner looks for.
A periodic string like `ACGTTGCA` repeated is NOT clean: it is a direct-repeat and
hairpin generator, so using one produces false test failures.

`clean_seq` below is validated against the scanner itself, so "clean" means clean by
the same criteria the tests are asserting on -- not by a hand-guessed property list.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from synbio_buildcheck.biophysical import Severity, score_gene  # noqa: E402


def _max_run(seq: str) -> int:
    best = run = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            run += 1
            best = max(best, run)
        else:
            run = 1
    return best if seq else 0


def clean_seq(length: int = 300, seed: int = 1234, gc: float = 0.50) -> str:
    """Build a sequence the scanner rates PASS.

    Regenerates from a deterministic seed chain until the full constraint scan returns
    severity PASS, so callers can rely on "no violations" without duplicating the rules.
    """
    bases = np.array(list("ACGT"))
    probs = np.array([(1 - gc) / 2, (1 - gc) / 2, gc / 2, gc / 2])
    for attempt in range(200):
        rng = np.random.default_rng(seed + attempt)
        seq = "".join(rng.choice(bases, size=length, p=probs))
        if _max_run(seq) >= 5:
            continue
        if score_gene(seq).severity is Severity.PASS:
            return seq
    raise RuntimeError(f"could not build a PASS sequence of length {length} from seed {seed}")


def clean_orf(length: int = 300, seed: int = 1234) -> str:
    """Alias used by test modules that just need a hazard-free sequence."""
    return clean_seq(length, seed=seed)


@pytest.fixture()
def clean_fasta(tmp_path) -> Path:
    """A one-record FASTA file containing a clean sequence."""
    path = tmp_path / "clean.fa"
    path.write_text(f">clean\n{clean_seq(300)}\n")
    return path
