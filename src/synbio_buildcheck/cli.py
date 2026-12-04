"""Typer command-line interface for synbio-buildcheck."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .biophysical import Severity, score_gene
from .ml_scorer import BuildabilityModel, generate_training_set, train_model
from .optimizer import optimize_codons

app = typer.Typer(
    add_completion=False,
    help="Synthesis manufacturability scoring and multi-objective codon optimization.",
)
console = Console()


def read_fasta(path: Path) -> dict[str, str]:
    """Read a FASTA file into {record_name: uppercase_sequence}."""
    if not path.exists():
        raise typer.BadParameter(f"FASTA file not found: {path}")
    records: dict[str, str] = {}
    name: str | None = None
    chunks: list[str] = []
    with path.open() as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records[name] = "".join(chunks).upper()
                name = line[1:].split()[0] if len(line) > 1 else f"seq{len(records) + 1}"
                chunks = []
            else:
                chunks.append(line)
    if name is not None:
        records[name] = "".join(chunks).upper()
    return records


def _severity_color(sev: Severity) -> str:
    return {
        Severity.PASS: "green",
        Severity.COMPLEX: "yellow",
        Severity.FAIL: "red",
    }[sev]


@app.command("score")
def score_cmd(
    fasta: Path = typer.Option(..., "--fasta", "-f", help="Input FASTA file"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Score every sequence in a FASTA file for synthesis manufacturability."""
    records = read_fasta(fasta)
    if not records:
        console.print("[red]No sequences found in FASTA[/red]")
        raise typer.Exit(code=1)

    results = []
    any_fail = False
    for name, seq in records.items():
        report = score_gene(seq)
        report_dict = report.to_dict()
        report_dict["name"] = name
        results.append(report_dict)
        if report.severity is Severity.FAIL:
            any_fail = True

    if json_out:
        typer.echo(json.dumps(results, indent=2))
    else:
        table = Table(title=f"Buildability: {fasta.name}")
        table.add_column("Record", style="bold")
        table.add_column("Length", justify="right")
        table.add_column("GC %", justify="right")
        table.add_column("Score", justify="right")
        table.add_column("Hairpin dG", justify="right")
        table.add_column("MaxHP", justify="right")
        table.add_column("Severity")
        table.add_column("Violations", justify="right")
        for r in results:
            table.add_row(
                r["name"],
                str(r["length"]),
                f"{r['gc_pct']:.1f}",
                f"{r['score']:.1f}",
                f"{r['hairpin_dg']:.2f}",
                str(r["max_homopolymer"]),
                f"[{_severity_color(Severity(r['severity']))}]{r['severity']}[/]",
                str(len(r["violations"])),
            )
        console.print(table)

    if any_fail:
        raise typer.Exit(code=1)


@app.command("optimize")
def optimize_cmd(
    protein: str = typer.Option(None, "--protein", "-p", help="Protein sequence, one-letter"),
    cds_fasta: Path | None = typer.Option(None, "--cds", help="Wild-type CDS FASTA instead"),
    host: str = typer.Option("ecoli", "--host", help="ecoli | yeast | human"),
    out: Path = typer.Option(Path("optimized.fa"), "--out", "-o", help="Output FASTA"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON instead of FASTA"),
) -> None:
    """Optimize codons for a protein or an existing CDS, preserving amino-acid identity."""
    if protein is None and cds_fasta is None:
        console.print("[red]Provide --protein or --cds[/red]")
        raise typer.Exit(code=1)

    if cds_fasta is not None:
        records = read_fasta(cds_fasta)
        if not records:
            console.print("[red]No sequences in CDS FASTA[/red]")
            raise typer.Exit(code=1)
        _name, dna = next(iter(records.items()))
        if len(dna) % 3 != 0:
            console.print("[red]CDS length not divisible by 3[/red]")
            raise typer.Exit(code=1)
        from .optimizer import CODON_TO_AA

        protein = "".join(CODON_TO_AA.get(dna[i : i + 3], "X") for i in range(0, len(dna), 3))

    assert protein is not None
    try:
        result = optimize_codons(protein, host=host)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    if json_out:
        typer.echo(json.dumps(result.to_dict(), indent=2))
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        fh.write(f">optimized host={result.host} cai={result.cai:.4f}\n")
        for i in range(0, len(result.dna), 70):
            fh.write(result.dna[i : i + 70] + "\n")

    console.print(
        f"[green]Optimized[/green] {len(result.protein)} aa -> {len(result.dna)} nt | "
        f"CAI={result.cai:.4f} | GC window "
        f"[{result.min_gc_window * 100:.1f}%, {result.max_gc_window * 100:.1f}%]"
    )
    if result.violations:
        console.print(f"[yellow]Residual constraints: {', '.join(result.violations)}[/yellow]")
    console.print(f"Wrote {out}")


@app.command("train")
def train_cmd(
    data: Path = typer.Option(..., "--data", "-d", help="Labeled feature CSV"),
    model_out: Path = typer.Option(Path("data/model.joblib"), "--model", "-m"),
    seed: int = typer.Option(42, "--seed"),
    generate: bool = typer.Option(
        False, "--generate", help="Generate synthetic training data instead of reading --data"
    ),
    rows: int = typer.Option(2000, "--rows"),
) -> None:
    """Train the buildability classifier."""
    if generate:
        df = generate_training_set(n=rows, seed=seed)
        data.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data, index=False)
        console.print(f"Generated {len(df)} synthetic sequences -> {data}")

    if not data.exists():
        console.print(f"[red]Training data not found: {data}[/red]")
        raise typer.Exit(code=1)

    model = train_model(data, seed=seed)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_out)
    console.print(
        f"[green]Trained[/green] train_auc={model.train_auc:.4f} "
        f"val_auc={model.val_auc:.4f} -> {model_out}"
    )


@app.command("predict")
def predict_cmd(
    fasta: Path = typer.Option(..., "--fasta", "-f"),
    model_path: Path = typer.Option(Path("data/model.joblib"), "--model", "-m"),
    top: int = typer.Option(5, "--top", help="Number of top features to show"),
) -> None:
    """Predict synthesis success probability for sequences using a trained model."""
    if not model_path.exists():
        console.print(f"[red]Model not found: {model_path} (run 'buildcheck train' first)[/red]")
        raise typer.Exit(code=1)

    model = BuildabilityModel.load(model_path)
    records = read_fasta(fasta)
    table = Table(title=f"Buildability predictions: {fasta.name}")
    table.add_column("Record", style="bold")
    table.add_column("P(success)", justify="right")
    table.add_column("Top features")

    for name, seq in records.items():
        prob, feats = model.score(seq)
        top_txt = ", ".join(f"{n}={v:.3f}" for n, v in feats[:top])
        table.add_row(name, f"{prob:.4f}", top_txt)

    console.print(table)


if __name__ == "__main__":
    app()
