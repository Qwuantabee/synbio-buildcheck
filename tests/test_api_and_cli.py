"""Tests for the FastAPI service and the Typer CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import clean_seq
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from synbio_buildcheck.api import app
from synbio_buildcheck.cli import app as cli_app

CLEAN = clean_seq(320, seed=99)


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


# --- API ---------------------------------------------------------------------------

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["service"] == "synbio-buildcheck"


def test_score_endpoint(client):
    r = client.post("/v1/score", json={"sequence": CLEAN})
    assert r.status_code == 200
    body = r.json()
    assert body["length"] == len(CLEAN)
    assert 0.0 <= body["score"] <= 100.0
    assert body["severity"] in ("pass", "complex", "fail")
    assert isinstance(body["violations"], list)


def test_score_endpoint_rejects_invalid_bases(client):
    r = client.post("/v1/score", json={"sequence": "ACGTXACGT"})
    assert r.status_code == 422


def test_score_endpoint_rejects_empty(client):
    r = client.post("/v1/score", json={"sequence": ""})
    assert r.status_code == 422


def test_optimize_endpoint(client):
    r = client.post("/v1/optimize", json={"protein": "MKTAYIAKQRQISFVK", "host": "ecoli"})
    assert r.status_code == 200
    body = r.json()
    assert len(body["optimized"]) == 16 * 3
    assert body["host"] == "ecoli"
    assert 0.0 <= body["cai"] <= 1.0


def test_optimize_endpoint_rejects_unknown_host(client):
    r = client.post("/v1/optimize", json={"protein": "MKT", "host": "drosophila"})
    assert r.status_code == 422


def test_optimize_endpoint_rejects_bad_residue(client):
    r = client.post("/v1/optimize", json={"protein": "MKTZ", "host": "ecoli"})
    assert r.status_code == 422


# --- CLI ---------------------------------------------------------------------------

def _write_fasta(path: Path, records: dict[str, str]) -> None:
    with path.open("w") as fh:
        for name, seq in records.items():
            fh.write(f">{name}\n{seq}\n")


def test_cli_help():
    result = CliRunner().invoke(cli_app, ["--help"])
    assert result.exit_code == 0
    assert "score" in result.output
    assert "optimize" in result.output
    assert "train" in result.output


def test_cli_score_table(tmp_path):
    fasta = tmp_path / "in.fa"
    _write_fasta(fasta, {"clean": CLEAN, "bad": "ACGT" * 50 + "A" * 16 + "ACGT" * 20})
    result = CliRunner().invoke(cli_app, ["score", "--fasta", str(fasta)])
    assert "clean" in result.output
    assert "bad" in result.output


def test_cli_score_json(tmp_path):
    fasta = tmp_path / "in.fa"
    _write_fasta(fasta, {"one": CLEAN})
    result = CliRunner().invoke(cli_app, ["score", "--fasta", str(fasta), "--json"])
    assert result.exit_code == 0
    assert '"severity"' in result.output


def test_cli_score_missing_file():
    result = CliRunner().invoke(cli_app, ["score", "--fasta", "/nonexistent/x.fa"])
    assert result.exit_code != 0


def test_cli_scored_fail_returns_nonzero(tmp_path):
    fasta = tmp_path / "in.fa"
    _write_fasta(fasta, {"bad": "ACGT" * 30 + "GGTCTC" + "ACGT" * 30})
    result = CliRunner().invoke(cli_app, ["score", "--fasta", str(fasta)])
    assert result.exit_code == 1


def test_cli_optimize_protein(tmp_path):
    out = tmp_path / "out.fa"
    result = CliRunner().invoke(
        cli_app,
        ["optimize", "--protein", "MKTAYIAK", "--host", "ecoli", "--out", str(out)],
    )
    assert result.exit_code == 0
    assert out.exists()
    text = out.read_text()
    assert text.startswith(">")


def test_cli_optimize_json(tmp_path):
    result = CliRunner().invoke(
        cli_app, ["optimize", "--protein", "MKT", "--host", "yeast", "--json"]
    )
    assert result.exit_code == 0
    assert '"cai"' in result.output


def test_cli_optimize_requires_input():
    result = CliRunner().invoke(cli_app, ["optimize"])
    assert result.exit_code == 1


def test_cli_optimize_from_cds(tmp_path):
    out = tmp_path / "o.fa"
    cds = tmp_path / "cds.fa"
    _write_fasta(cds, {"cds": "ATGGCTACTGCTTAA"})
    result = CliRunner().invoke(
        cli_app, ["optimize", "--cds", str(cds), "--host", "ecoli", "--out", str(out)]
    )
    assert result.exit_code == 0
    assert out.exists()


def test_cli_train_and_predict(tmp_path):
    data = tmp_path / "bench.csv"
    model = tmp_path / "m.joblib"
    r1 = CliRunner().invoke(
        cli_app,
        ["train", "--data", str(data), "--model", str(model), "--generate", "--rows", "300"],
    )
    assert r1.exit_code == 0
    assert model.exists()

    fasta = tmp_path / "p.fa"
    _write_fasta(fasta, {"x": CLEAN})
    r2 = CliRunner().invoke(
        cli_app, ["predict", "--fasta", str(fasta), "--model", str(model)]
    )
    assert r2.exit_code == 0
    assert "P(success)" in r2.output


def test_cli_predict_missing_model(tmp_path):
    fasta = tmp_path / "p.fa"
    _write_fasta(fasta, {"x": CLEAN})
    result = CliRunner().invoke(
        cli_app, ["predict", "--fasta", str(fasta), "--model", str(tmp_path / "nope.joblib")]
    )
    assert result.exit_code == 1
