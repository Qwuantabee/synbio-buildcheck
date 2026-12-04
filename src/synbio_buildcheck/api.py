"""FastAPI service exposing buildability scoring and codon optimization."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from .biophysical import score_gene
from .optimizer import HOST_ALIASES, optimize_codons

app = FastAPI(
    title="synbio-buildcheck",
    version="0.1.0",
    description=(
        "Synthesis manufacturability scoring and multi-objective codon optimization "
        "for gene and oligo-pool synthesis."
    ),
)


class ScoreRequest(BaseModel):
    """Request body for /v1/score."""

    sequence: str = Field(..., min_length=1, description="DNA sequence (ACGT)")

    @field_validator("sequence")
    @classmethod
    def _validate_dna(cls, v: str) -> str:
        upper = v.strip().upper()
        if not upper:
            raise ValueError("sequence must not be empty")
        bad = set(upper) - set("ACGT")
        if bad:
            raise ValueError(f"sequence contains non-ACGT characters: {sorted(bad)}")
        return upper


class OptimizeRequest(BaseModel):
    """Request body for /v1/optimize."""

    protein: str = Field(..., min_length=1, description="Protein sequence, one-letter codes")
    host: str = Field("ecoli", description="Target host: ecoli, yeast, or human")

    @field_validator("host")
    @classmethod
    def _validate_host(cls, v: str) -> str:
        key = v.strip().lower()
        if key not in HOST_ALIASES:
            raise ValueError(
                f"unknown host '{v}'; supported: {', '.join(sorted(set(HOST_ALIASES)))}"
            )
        return key

    @field_validator("protein")
    @classmethod
    def _validate_protein(cls, v: str) -> str:
        upper = v.strip().upper()
        if not upper:
            raise ValueError("protein must not be empty")
        return upper


class ViolationOut(BaseModel):
    """One constraint violation."""

    code: str
    severity: str
    start: int
    end: int
    detail: str


class ScoreResponse(BaseModel):
    """Response body for /v1/score."""

    length: int
    gc_pct: float
    score: float
    severity: str
    hairpin_dg: float
    max_homopolymer: int
    gc_window_min: float
    gc_window_max: float
    violations: list[ViolationOut]


class OptimizeResponse(BaseModel):
    """Response body for /v1/optimize."""

    optimized: str
    protein: str
    host: str
    length_nt: int
    cai: float
    min_gc_window: float
    max_gc_window: float
    violations: list[str]


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok", "service": "synbio-buildcheck", "version": "0.1.0"}


@app.post("/v1/score", response_model=ScoreResponse)
def score_endpoint(req: ScoreRequest) -> ScoreResponse:
    """Score a DNA sequence for synthesis manufacturability."""
    try:
        report = score_gene(req.sequence)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    payload = report.to_dict()
    return ScoreResponse(**payload)


@app.post("/v1/optimize", response_model=OptimizeResponse)
def optimize_endpoint(req: OptimizeRequest) -> OptimizeResponse:
    """Optimize codons for a protein, preserving 100% amino-acid identity."""
    try:
        result = optimize_codons(req.protein, host=req.host)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    d = result.to_dict()
    return OptimizeResponse(
        optimized=d["dna"],
        protein=d["protein"],
        host=d["host"],
        length_nt=d["length_nt"],
        cai=d["cai"],
        min_gc_window=d["min_gc_window"],
        max_gc_window=d["max_gc_window"],
        violations=d["violations"],
    )
