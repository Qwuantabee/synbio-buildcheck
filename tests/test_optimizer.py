"""Tests for the beam-search codon optimizer.

The critical invariant is 100% amino-acid identity. Everything else (CAI improvement,
repeatability, forbidden-site avoidance) is a property check on top of it.
"""

from __future__ import annotations

import pytest

from synbio_buildcheck.optimizer import (
    CAI_REFERENCE,
    CODON_TABLE,
    calculate_cai,
    optimize_codons,
    resolve_host,
    translate,
)

PROTEINS = [
    "MKT",
    "MKTAYIAKQRQISFVKSHFSRQ",
    "MDSKGSSQKGSRLLLLLVVSNLLLCQGVVSTPVCPNGPGNCQVSLRDLFDRAVMVSHYIHDLSS",
    "M" + "A" * 50,
    "MWQ" * 60,
]


@pytest.mark.parametrize("protein", PROTEINS)
@pytest.mark.parametrize("host", ["ecoli", "yeast", "human"])
def test_identity_preserved(protein, host):
    result = optimize_codons(protein, host=host)
    assert len(result.dna) == len(protein) * 3
    assert translate(result.dna) == protein


def test_single_amino_acid():
    result = optimize_codons("M", host="ecoli")
    assert result.dna == "ATG"
    assert translate(result.dna) == "M"


def test_deterministic():
    p = "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFP"
    a = optimize_codons(p, host="ecoli").dna
    b = optimize_codons(p, host="ecoli").dna
    assert a == b


def test_host_choice_changes_output():
    p = "MKKLLLLLLAAAAGGGSSSTTT"
    ecoli = optimize_codons(p, host="ecoli").dna
    human = optimize_codons(p, host="human").dna
    assert ecoli != human, "different hosts should select different codons"


def test_no_internal_stop_codons():
    p = "MKTAYIAKQRQISFVK"
    dna = optimize_codons(p, host="ecoli").dna
    for i in range(0, len(dna), 3):
        assert dna[i : i + 3] not in ("TAA", "TAG", "TGA")


def test_forbidden_site_avoided_when_possible():
    # Build a protein whose naive optimal codons could create a BsaI site; the optimizer
    # must search around it. GGTCTC = Gly(GGT) + Leu(CTC).
    p = "M" + "GL" * 6 + "K"
    result = optimize_codons(p, host="ecoli")
    assert "GGTCTC" not in result.dna
    assert translate(result.dna) == p


def test_custom_forbidden_sites():
    p = "M" + "GL" * 4 + "K"
    result = optimize_codons(p, host="ecoli", forbidden_sites=("GAATTC",))
    assert translate(result.dna) == p


def test_cai_increases_vs_naive():
    p = "MKTAYIAKQRQISFVKSHFSRQ"
    optimized = optimize_codons(p, host="ecoli")
    # Naive: always first codon in the family list
    naive = "".join(CODON_TABLE[aa][0] for aa in p)
    naive_cai = calculate_cai(naive, "ecoli")
    assert optimized.cai >= naive_cai - 1e-9


def test_cai_range():
    p = "MKTAYIAKQRQISFVK"
    result = optimize_codons(p, host="yeast")
    assert 0.0 <= result.cai <= 1.0 + 1e-9


def test_cai_rejects_partial_codon():
    with pytest.raises(ValueError):
        calculate_cai("ACGT", "ecoli")


def test_unknown_host_rejected():
    with pytest.raises(ValueError, match="Unknown host"):
        optimize_codons("MKT", host="drosophila")


def test_unknown_residue_rejected():
    with pytest.raises(ValueError, match="Unknown amino-acid"):
        optimize_codons("MKTZ", host="ecoli")


def test_empty_protein_rejected():
    with pytest.raises(ValueError):
        optimize_codons("", host="ecoli")


def test_host_aliases():
    assert resolve_host("E. coli") == "ecoli"
    assert resolve_host("K12") == "ecoli"
    assert resolve_host("H. sapiens") == "human"
    assert resolve_host("s. cerevisiae") == "yeast"


def test_long_protein_completes():
    p = "M" + ("ACDEFGHIKLMNPQRSTVWY" * 25)  # 500 aa
    result = optimize_codons(p, host="ecoli")
    assert len(result.dna) == len(p) * 3
    assert translate(result.dna) == p


def test_all_hosts_have_full_sense_codon_coverage():
    # Stop codons carry no CAI weight, so they are intentionally absent from the tables.
    for host, table in CAI_REFERENCE.items():
        for aa, codons in CODON_TABLE.items():
            if aa == "*":
                continue
            for codon in codons:
                assert codon in table, f"{host} missing {codon}"


def test_to_dict_shape():
    d = optimize_codons("MKT", host="ecoli").to_dict()
    assert set(d) == {
        "dna",
        "protein",
        "host",
        "length_nt",
        "cai",
        "min_gc_window",
        "max_gc_window",
        "violations",
    }
