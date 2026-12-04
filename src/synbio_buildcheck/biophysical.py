"""Sequence complexity and synthesis-constraint scanner.

Implements exact biophysical checks that a DNA synthesis vendor applies before a
sequence enters a build pipeline: GC composition in sliding windows, homopolymer
runs, direct/inverted repeats, 5' hairpin secondary structure via nearest-neighbour
thermodynamics, and biological motif hazards.

Nearest-neighbour thermodynamic parameters are the unified DNA/DNA set from
SantaLucia J. (1998) PNAS 95:1460-1465, Table 2 (1 M NaCl, 25 C reference state).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import StrEnum

# --------------------------------------------------------------------------------------
# Nearest-neighbour thermodynamic parameters (SantaLucia 1998, unified)
# key: 5'->3' dinucleotide on the top strand. dH kcal/mol, dS cal/(mol*K).
# --------------------------------------------------------------------------------------
NN_PARAMS: dict[str, tuple[float, float]] = {
    "AA": (-7.9, -22.2),
    "TT": (-7.9, -22.2),
    "AT": (-7.2, -20.4),
    "TA": (-7.2, -21.3),
    "CA": (-8.5, -22.7),
    "TG": (-8.5, -22.7),
    "GT": (-8.4, -22.4),
    "AC": (-8.4, -22.4),
    "CT": (-7.8, -21.0),
    "AG": (-7.8, -21.0),
    "GA": (-8.2, -22.2),
    "TC": (-8.2, -22.2),
    "CG": (-10.6, -27.2),
    "GC": (-9.8, -24.4),
    "GG": (-8.0, -19.9),
    "CC": (-8.0, -19.9),
}

R_GAS = 1.98720425864083e-3  # kcal/(mol*K)

# Free-energy penalty of a hairpin loop, by loop length (kcal/mol).
# Values follow the standard loop-length table used in RNA/DNA folding heuristics;
# lengths beyond the table are extrapolated logarithmically (documented below).
LOOP_PENALTY: dict[int, float] = {
    3: 5.4,
    4: 5.6,
    5: 5.7,
    6: 5.4,
    7: 6.0,
    8: 6.1,
    9: 6.5,
}


def loop_penalty(loop_len: int) -> float:
    """Loop free-energy penalty in kcal/mol for a hairpin loop of `loop_len` bases."""
    if loop_len < 3:
        # Physically impossible hairpin (steric clash); treat as maximally unfavourable.
        return 12.0
    if loop_len in LOOP_PENALTY:
        return LOOP_PENALTY[loop_len]
    # Extrapolate: dG_loop grows ~ 1.75*R*T*ln(n) (Jacobson-Stockmayer) plus a constant.
    return LOOP_PENALTY[9] + 1.75 * R_GAS * 298.15 * math.log(loop_len / 9.0) * 1000.0 / 1000.0


def nn_duplex_dg(seq: str, temp_c: float = 37.0) -> float:
    """Duplex free energy (kcal/mol) of a perfectly matched DNA duplex from NN parameters.

    Includes initiation terms and a salt-independent reference correction. The result is
    negative for a favourable (stable) duplex, as is conventional.
    """
    seq = seq.upper()
    if len(seq) < 2:
        return 0.0
    dh = 0.0
    ds = 0.0
    for i in range(len(seq) - 1):
        pair = seq[i : i + 2]
        if pair not in NN_PARAMS:
            raise ValueError(f"Invalid dinucleotide '{pair}' in sequence")
        h, s = NN_PARAMS[pair]
        dh += h
        ds += s
    # Initiation with terminal G/C adjustment (SantaLucia 1998): dS_init = -5.7 cal/mol/K
    ds += -5.7
    if seq[0] in "GC":
        ds += 0.2
    if seq[-1] in "GC":
        ds += 0.2
    t_kelvin = temp_c + 273.15
    return dh - t_kelvin * (ds / 1000.0)


def gc_fraction(seq: str) -> float:
    """Fraction of G/C bases, 0.0-1.0."""
    if not seq:
        return 0.0
    return (seq.count("G") + seq.count("C")) / len(seq)


def gc_windows(seq: str, window: int = 50, step: int = 1) -> list[tuple[int, float]]:
    """(start_index, gc_fraction) for every window of `window` bases."""
    out: list[tuple[int, float]] = []
    if len(seq) < window:
        return out
    for start in range(0, len(seq) - window + 1, step):
        sub = seq[start : start + window]
        out.append((start, gc_fraction(sub)))
    return out


class Severity(StrEnum):
    """Overall buildability verdict."""

    PASS = "pass"
    COMPLEX = "complex"
    FAIL = "fail"


@dataclass(frozen=True)
class Violation:
    """A single constraint violation at a resolved coordinate range."""

    code: str
    severity: Severity
    start: int
    end: int
    detail: str


@dataclass
class BuildReport:
    """Complete manufacturability report for one DNA sequence."""

    sequence: str
    length: int
    gc_pct: float
    score: float
    severity: Severity
    violations: list[Violation] = field(default_factory=list)
    hairpin_dg: float = 0.0
    max_homopolymer: int = 0
    gc_window_min: float = 0.0
    gc_window_max: float = 0.0

    def to_dict(self) -> dict:
        return {
            "length": self.length,
            "gc_pct": round(self.gc_pct, 4),
            "score": round(self.score, 2),
            "severity": self.severity.value,
            "hairpin_dg": round(self.hairpin_dg, 3),
            "max_homopolymer": self.max_homopolymer,
            "gc_window_min": round(self.gc_window_min, 4),
            "gc_window_max": round(self.gc_window_max, 4),
            "violations": [
                {
                    "code": v.code,
                    "severity": v.severity.value,
                    "start": v.start,
                    "end": v.end,
                    "detail": v.detail,
                }
                for v in self.violations
            ],
        }


# Motif hazards. Each entry: (code, regex, severity, human detail)
MOTIF_HAZARDS: list[tuple[str, str, Severity, str]] = [
    (
        "TT_TERMINATOR",
        r"A{5,}|T{5,}",
        Severity.COMPLEX,
        "Poly-A/T tract: transcriptional terminator-like",
    ),
    ("SD_STRONG", r"TAAGGAG|GGAGG", Severity.COMPLEX, "Strong Shine-Dalgarno RBS-like motif"),
    ("SIGMA70_MINUS10", r"TATAAT|TATAAA", Severity.COMPLEX, "E. coli sigma70 -10 consensus match"),
    ("SIGMA70_MINUS35", r"TTGACA|TTGACT", Severity.COMPLEX, "E. coli sigma70 -35 consensus match"),
    ("CCDB_HOMOLOGY", r"ATGTTCGTG|CAGTTTACG", Severity.FAIL, "CcdB toxin homology seed"),
]

TYPE_IIS_SITES: dict[str, str] = {
    "BsaI": "GGTCTC",
    "BsmBI": "CGTCTC",
    "SapI": "GCTCTTC",
}


def _homopolymer_max(seq: str) -> int:
    if not seq:
        return 0
    best = 1
    run = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            run += 1
            best = max(best, run)
        else:
            run = 1
    return best


def _homopolymer_violations(seq: str) -> tuple[list[Violation], int]:
    out: list[Violation] = []
    if not seq:
        return out, 0
    start = 0
    best = 1
    for i in range(1, len(seq) + 1):
        if i == len(seq) or seq[i] != seq[i - 1]:
            run_len = i - start
            best = max(best, run_len)
            if run_len >= 14:
                out.append(
                    Violation(
                        "HOMOPOLYMER_HARD",
                        Severity.FAIL,
                        start,
                        i,
                        f"{run_len} bp homopolymer of '{seq[start]}' (hard synthesis limit 14)",
                    )
                )
            elif run_len >= 10:
                out.append(
                    Violation(
                        "HOMOPOLYMER_WARN",
                        Severity.COMPLEX,
                        start,
                        i,
                        f"{run_len} bp homopolymer of '{seq[start]}' (warning threshold 10)",
                    )
                )
            start = i
    return out, best


def _direct_repeats(seq: str, min_len: int = 10) -> list[Violation]:
    """Find repeated occurrences of any substring >= min_len (non-overlapping pairs)."""
    out: list[Violation] = []
    seen: dict[str, int] = {}
    n = len(seq)
    for i in range(n - min_len + 1):
        kmer = seq[i : i + min_len]
        if kmer in seen:
            first = seen[kmer]
            out.append(
                Violation(
                    "DIRECT_REPEAT",
                    Severity.COMPLEX,
                    first,
                    i + min_len,
                    f"'{kmer}' repeated at {first} and {i}",
                )
            )
        else:
            seen[kmer] = i
    return out


def _short_tandem_repeats(seq: str, min_unit: int = 3, max_unit: int = 9, min_copies: int = 3):
    out: list[Violation] = []
    n = len(seq)
    i = 0
    while i < n:
        matched = False
        for unit_len in range(min_unit, max_unit + 1):
            if i + unit_len * min_copies > n:
                continue
            unit = seq[i : i + unit_len]
            copies = 1
            pos = i + unit_len
            while pos + unit_len <= n and seq[pos : pos + unit_len] == unit:
                copies += 1
                pos += unit_len
            if copies >= min_copies:
                out.append(
                    Violation(
                        "TANDEM_REPEAT",
                        Severity.COMPLEX,
                        i,
                        pos,
                        f"'{unit}' x{copies} tandem repeat",
                    )
                )
                i = pos
                matched = True
                break
        if not matched:
            i += 1
    return out


_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def find_hairpin(seq: str) -> tuple[float, int, int]:
    """Best (most stable) hairpin in the first 48 bp.

    Exhaustively scans stem start, stem length (3-12 bp) and loop length (3+), requiring
    the two stem halves to be reverse complements. Returns
    (dg_kcal_mol, stem_start, stem_len). A more negative dG means a more stable — and
    therefore more hazardous — hairpin. Returns (0.0, -1, 0) when no stem of >= 3 bp
    exists.
    """
    region = seq[:48].upper()
    n = len(region)
    best_dg = 0.0
    best_start = -1
    best_len = 0

    for stem_start in range(n):
        for stem_len in range(3, 13):
            loop_start = stem_start + stem_len
            two_stem = stem_start + 2 * stem_len
            if two_stem > n:
                break
            left = region[stem_start:loop_start]
            for loop_len in range(3, n - two_stem + 1):
                right_start = loop_start + loop_len
                right = region[right_start : right_start + stem_len]
                if len(right) < stem_len:
                    break
                if right != reverse_complement(left):
                    continue
                stem_dg = nn_duplex_dg(left, temp_c=37.0)
                dg = stem_dg + loop_penalty(loop_len)
                if dg < best_dg:
                    best_dg = dg
                    best_start = stem_start
                    best_len = stem_len
    return best_dg, best_start, best_len


def _validate(seq: str) -> str:
    if not seq:
        raise ValueError("Sequence must not be empty")
    upper = seq.upper()
    bad = set(upper) - set("ACGT")
    if bad:
        raise ValueError(f"Sequence contains non-ACGT characters: {sorted(bad)}")
    return upper


def score_gene(seq: str, extra_restriction_sites: dict[str, str] | None = None) -> BuildReport:
    """Run the full manufacturability scan and return a scored BuildReport.

    Scoring: start at 100 and subtract weighted penalties per violation class, floored
    at 0. Any FAIL-severity violation forces the overall severity to FAIL; otherwise any
    COMPLEX violation yields COMPLEX; a clean sequence is PASS.
    """
    seq = _validate(seq)
    violations: list[Violation] = []

    # GC composition
    overall_gc = gc_fraction(seq)
    windows = gc_windows(seq, window=50)
    win_fracs = [f for _, f in windows]
    gc_min = min(win_fracs) if win_fracs else overall_gc
    gc_max = max(win_fracs) if win_fracs else overall_gc

    if windows:
        for start, frac in windows:
            if frac < 0.35:
                violations.append(
                    Violation(
                        "GC_WINDOW_LOW",
                        Severity.COMPLEX,
                        start,
                        start + 50,
                        f"50 bp GC {frac * 100:.1f}% below 35%",
                    )
                )
            elif frac > 0.65:
                violations.append(
                    Violation(
                        "GC_WINDOW_HIGH",
                        Severity.COMPLEX,
                        start,
                        start + 50,
                        f"50 bp GC {frac * 100:.1f}% above 65%",
                    )
                )
    elif overall_gc < 0.25 or overall_gc > 0.65:
        violations.append(
            Violation(
                "GC_GLOBAL",
                Severity.COMPLEX,
                0,
                len(seq),
                f"global GC {overall_gc * 100:.1f}% outside 25-65%",
            )
        )

    # Homopolymers
    hp_viols, max_hp = _homopolymer_violations(seq)
    violations.extend(hp_viols)

    # Repeats
    violations.extend(_direct_repeats(seq, min_len=10))
    violations.extend(_short_tandem_repeats(seq))

    # Motif hazards
    for code, pattern, sev, detail in MOTIF_HAZARDS:
        for m in re.finditer(pattern, seq):
            violations.append(Violation(code, sev, m.start(), m.end(), detail))

    # Type IIS restriction sites (plus any caller-supplied sites)
    sites = dict(TYPE_IIS_SITES)
    if extra_restriction_sites:
        sites.update(extra_restriction_sites)
    for enzyme, site in sites.items():
        for m in re.finditer(site, seq):
            violations.append(
                Violation(
                    "TYPE_IIS_SITE",
                    Severity.FAIL,
                    m.start(),
                    m.end(),
                    f"{enzyme} recognition site {site}",
                )
            )
        rc = reverse_complement(site)
        if rc != site:
            for m in re.finditer(rc, seq):
                violations.append(
                    Violation(
                        "TYPE_IIS_SITE",
                        Severity.FAIL,
                        m.start(),
                        m.end(),
                        f"{enzyme} recognition site {rc} (reverse complement)",
                    )
                )

    # 5' hairpin secondary structure
    hairpin_dg, hp_start, hp_len = find_hairpin(seq)
    if hairpin_dg < -8.0 and hp_start >= 0:
        violations.append(
            Violation(
                "HAIRPIN_5PRIME",
                Severity.FAIL,
                hp_start,
                hp_start + hp_len,
                f"5' hairpin dG {hairpin_dg:.2f} kcal/mol (limit -8.0)",
            )
        )
    elif hairpin_dg < -6.0 and hp_start >= 0:
        violations.append(
            Violation(
                "HAIRPIN_5PRIME_WARN",
                Severity.COMPLEX,
                hp_start,
                hp_start + hp_len,
                f"5' hairpin dG {hairpin_dg:.2f} kcal/mol (warning -6.0)",
            )
        )

    # Scoring: weighted penalties, floored at zero.
    weights = {
        Severity.FAIL: 18.0,
        Severity.COMPLEX: 3.5,
    }
    penalty = 0.0
    for v in violations:
        penalty += weights[v.severity]
    score = max(0.0, 100.0 - penalty)

    if any(v.severity is Severity.FAIL for v in violations):
        severity = Severity.FAIL
    elif any(v.severity is Severity.COMPLEX for v in violations):
        severity = Severity.COMPLEX
    else:
        severity = Severity.PASS

    return BuildReport(
        sequence=seq,
        length=len(seq),
        gc_pct=overall_gc * 100.0,
        score=score,
        severity=severity,
        violations=violations,
        hairpin_dg=hairpin_dg,
        max_homopolymer=max_hp,
        gc_window_min=gc_min,
        gc_window_max=gc_max,
    )
