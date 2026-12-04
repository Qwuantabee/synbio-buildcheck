"""Tests for the biophysical constraint scanner.

Known-answer checks: a clean ORF passes, homopolymers fail at the right coordinates,
GC-window violations land at the right indices, and thermodynamic values have the
correct sign and monotonicity.
"""

from __future__ import annotations

import pytest
from conftest import clean_seq

from synbio_buildcheck.biophysical import (
    BuildReport,
    Severity,
    find_hairpin,
    gc_fraction,
    gc_windows,
    nn_duplex_dg,
    reverse_complement,
    score_gene,
)


def _clean_orf(length: int = 300) -> str:
    """A genuinely clean sequence: seeded random, balanced GC, no repeats."""
    return clean_seq(length)


def test_clean_orf_passes():
    report = score_gene(_clean_orf(300))
    assert isinstance(report, BuildReport)
    assert report.length == 300
    assert report.severity in (Severity.PASS, Severity.COMPLEX)
    assert report.score > 0


def test_gc_fraction_and_windows():
    seq = "GGCC" * 50
    assert gc_fraction(seq) == pytest.approx(1.0)
    windows = gc_windows(seq, window=50)
    assert windows
    for _start, frac in windows:
        assert frac == pytest.approx(1.0)


def test_gc_window_violation_indices():
    # 55 bp of AT then GC-rich: the low-GC windows must start in the AT region
    seq = "AT" * 30 + "GC" * 60
    report = score_gene(seq)
    low = [v for v in report.violations if v.code == "GC_WINDOW_LOW"]
    assert low, "expected low-GC window violations"
    for v in low:
        assert v.start < 60


def test_homopolymer_hard_failure():
    seq = _clean_orf(200)
    injected = seq[:100] + "A" * 15 + seq[115:]
    report = score_gene(injected)
    hard = [v for v in report.violations if v.code == "HOMOPOLYMER_HARD"]
    assert len(hard) == 1
    v = hard[0]
    assert v.severity is Severity.FAIL
    # The run may extend one base left/right if the flanking base happens to match.
    assert v.start <= 100 <= v.start + 1
    assert v.end >= 115
    assert v.end - v.start >= 15
    assert report.severity is Severity.FAIL
    assert report.max_homopolymer >= 15


def test_homopolymer_warning_threshold():
    seq = _clean_orf(200)
    injected = seq[:50] + "T" * 10 + seq[60:]
    report = score_gene(injected)
    warns = [v for v in report.violations if v.code == "HOMOPOLYMER_WARN"]
    assert len(warns) == 1
    assert warns[0].severity is Severity.COMPLEX
    assert warns[0].start == 50


def test_type_iis_site_fails():
    seq = _clean_orf(240)
    injected = seq[:120] + "GGTCTC" + seq[126:]
    report = score_gene(injected)
    sites = [v for v in report.violations if v.code == "TYPE_IIS_SITE"]
    assert sites
    assert any(v.severity is Severity.FAIL for v in sites)
    assert report.severity is Severity.FAIL


def test_extra_restriction_sites_supported():
    seq = _clean_orf(240)
    injected = seq[:120] + "GAATTC" + seq[126:]
    report = score_gene(injected, extra_restriction_sites={"EcoRI": "GAATTC"})
    assert any("EcoRI" in v.detail for v in report.violations)


def test_direct_repeat_detected():
    block = "ACGTGCATTG"  # 10 bp, no internal hazard
    seq = _clean_orf(100) + block + _clean_orf(40) + block + _clean_orf(100)
    report = score_gene(seq)
    assert any(v.code == "DIRECT_REPEAT" for v in report.violations)


def test_tandem_repeat_detected():
    seq = _clean_orf(100) + "CAG" * 8 + _clean_orf(200)
    report = score_gene(seq)
    assert any(v.code == "TANDEM_REPEAT" for v in report.violations)


def test_shine_dalgarno_flagged():
    seq = _clean_orf(120) + "TAAGGAG" + _clean_orf(120)
    report = score_gene(seq)
    assert any(v.code == "SD_STRONG" for v in report.violations)


def test_non_acgt_rejected():
    with pytest.raises(ValueError, match="non-ACGT"):
        score_gene("ACGTXACGT")


def test_empty_rejected():
    with pytest.raises(ValueError):
        score_gene("")


def test_reverse_complement():
    assert reverse_complement("ACGT") == "ACGT"
    assert reverse_complement("AAAA") == "TTTT"
    assert reverse_complement("GGTCTC") == "GAGACC"


def test_nn_duplex_dg_negative_and_scales():
    short = nn_duplex_dg("GCGC", temp_c=37.0)
    long = nn_duplex_dg("GCGCGCGCGC", temp_c=37.0)
    assert short < 0
    assert long < short, "longer duplex should be more favourable (more negative)"


def test_nn_dg_temperature_dependence():
    seq = "GCATGCATGCATGC"
    dg_37 = nn_duplex_dg(seq, temp_c=37.0)
    dg_70 = nn_duplex_dg(seq, temp_c=70.0)
    assert dg_70 > dg_37, "higher temperature makes duplex formation less favourable"


def test_hairpin_detected_for_stem_loop():
    # 5' stem of 6 bp, loop of 4, reverse-complement stem
    stem = "GCATGC"
    loop = "TTTT"
    rstem = reverse_complement(stem)
    seq = stem + loop + rstem + _clean_orf(100)
    dg, start, stem_len = find_hairpin(seq)
    assert dg < 0, "a real stem-loop must have favourable dG"
    assert start == 0
    assert stem_len >= 6


def test_no_hairpin_for_clean_sequence():
    dg, start, _stem_len = find_hairpin(_clean_orf(48))
    # Either no stem, or a weak one; it must not trip the -6 warning band
    assert dg >= -6.0 or start < 0


def test_score_decreases_with_hazards():
    clean = score_gene(_clean_orf(300)).score
    hazardous = score_gene(_clean_orf(150) + "A" * 16 + _clean_orf(134)).score
    assert hazardous < clean


def test_report_to_dict_shape():
    d = score_gene(_clean_orf(150)).to_dict()
    for key in (
        "length",
        "gc_pct",
        "score",
        "severity",
        "hairpin_dg",
        "max_homopolymer",
        "gc_window_min",
        "gc_window_max",
        "violations",
    ):
        assert key in d
    assert isinstance(d["violations"], list)
