"""Generate publication-grade README figures from real repository outputs.

Deterministic (seed=42) for all data generation, model fits, and plots; optimizer
timings are measured live on identical inputs for both the original prefix-rebuild
implementation and the incremental-state implementation.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_optimizer_original import optimize_original as _optimize_original  # noqa: E402

from synbio_buildcheck.biophysical import Severity, score_gene  # noqa: E402
from synbio_buildcheck.ml_scorer import FEATURE_NAMES, train_model  # noqa: E402
from synbio_buildcheck.optimizer import (  # noqa: E402
    CODON_TABLE,
    calculate_cai,
    optimize_codons,
    translate,
)

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Cohesive muted, colorblind-safe palette
SLATE_DARK = "#0F172A"
SLATE = "#1E293B"
MUTED = "#475569"
GRAY = "#94A3B8"
GRID = "#E2E8F0"
SPINE = "#CBD5E1"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.2,
        "axes.labelcolor": SLATE,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "legend.frameon": False,
        "legend.fontsize": 8.4,
    }
)


def _read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    name: str | None = None
    chunks: list[str] = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                seqs[name] = "".join(chunks)
            name = line[1:].split()[0]
            chunks = []
        elif line.strip():
            chunks.append(line.strip())
    if name is not None:
        seqs[name] = "".join(chunks)
    return seqs


def _format_ms(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f} s"
    return f"{ms:.0f} ms"


def _violation_summary_tag(report) -> str:
    """Compact human-readable summary of primary violations for a construct."""
    if not report.violations:
        return "clean"
    counts = Counter(v.code for v in report.violations)
    parts: list[str] = []
    # Hard failures first
    if counts["HOMOPOLYMER_HARD"]:
        parts.append(f"homopolymer ({report.max_homopolymer} bp)")
    if counts["TYPE_IIS_SITE"]:
        n = counts["TYPE_IIS_SITE"]
        parts.append("Type IIS" if n == 1 else f"Type IIS ({n}x)")
    if counts["HAIRPIN_5PRIME"]:
        parts.append(f"5' hairpin ({report.hairpin_dg:.1f})")
    if counts["CCDB_HOMOLOGY"]:
        parts.append("CcdB seed")
    # Dominant warnings
    if counts["GC_WINDOW_LOW"]:
        parts.append(f"low GC ({counts['GC_WINDOW_LOW']}x)")
    if counts["GC_WINDOW_HIGH"]:
        parts.append(f"high GC ({counts['GC_WINDOW_HIGH']}x)")
    if counts["DIRECT_REPEAT"]:
        parts.append(f"direct rep ({counts['DIRECT_REPEAT']}x)")
    if len(parts) < 3 and counts["TANDEM_REPEAT"]:
        parts.append(f"tandem rep ({counts['TANDEM_REPEAT']}x)")
    if len(parts) < 3 and counts["TT_TERMINATOR"]:
        parts.append(f"poly-A/T ({counts['TT_TERMINATOR']}x)")
    if len(parts) < 3 and counts["SIGMA70_MINUS10"]:
        parts.append(f"σ70 ({counts['SIGMA70_MINUS10']}x)")
    return ", ".join(parts[:3])


def _set_header(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    *,
    x: float = 0.02,
    y_title: float = 0.975,
    y_sub: float = 0.925,
) -> None:
    fig.text(
        x, y_title, title, fontsize=11.5, fontweight="bold", color=SLATE_DARK, ha="left", va="top"
    )
    fig.text(x, y_sub, subtitle, fontsize=8.8, color=MUTED, ha="left", va="top")


# ----------------------------------------------------------------------------
# 1. Buildability score by construct (horizontal sorted lollipop + tags)
# ----------------------------------------------------------------------------
seqs = _read_fasta(ROOT / "data" / "genes.fasta")
records = []
reports: dict[str, object] = {}
for nm, s in seqs.items():
    r = score_gene(s)
    reports[nm] = r
    records.append(
        {
            "gene": nm,
            "score": r.score,
            "severity": r.severity.value,
            "gc": r.gc_pct,
            "hairpin": r.hairpin_dg,
            "n_viol": len(r.violations),
            "len": r.length,
            "tag": _violation_summary_tag(r),
        }
    )

df = pd.DataFrame(records)
# Order top-to-bottom: pass (0), complex (1), fail (2); within group sort score desc, name asc
group_order = {"pass": 0, "complex": 1, "fail": 2}
df["rank"] = df["severity"].map(group_order)
df = df.sort_values(["rank", "score", "gene"], ascending=[True, False, True]).reset_index(drop=True)

sev_colors = {"pass": TEAL, "complex": AMBER, "fail": CRIMSON}
sev_counts = df["severity"].value_counts().to_dict()
n_zero = int((df["score"] == 0.0).sum())

fig, ax = plt.subplots(figsize=(9.0, 6.4))
y_pos = np.arange(len(df))[::-1]

for idx, row in df.iterrows():
    y = y_pos[idx]
    col = sev_colors[row["severity"]]
    sc = float(row["score"])
    if sc > 0:
        ax.barh(y, sc, height=0.52, color=col, alpha=0.22, edgecolor="none", zorder=2)
        ax.hlines(y, 0, sc, color=col, lw=2.2, zorder=3)
        ax.scatter([sc], [y], color=col, s=38, zorder=4, edgecolors="white", linewidths=0.7)
    else:
        # Explicit floor-at-zero marker so score=0 never looks like missing data
        ax.scatter(
            [0.0],
            [y],
            facecolor="white",
            edgecolor=col,
            s=46,
            linewidths=1.8,
            zorder=4,
        )
    # Score number right after marker (or right of zero dot)
    score_x = max(sc, 0.0) + 2.4
    score_txt = "100" if sc == 100.0 else f"{sc:.1f}"
    ax.text(
        score_x,
        y,
        score_txt,
        va="center",
        ha="left",
        fontsize=8.0,
        fontweight="bold",
        color=col if sc == 0.0 else SLATE,
    )
    # Right-aligned violation summary column
    ax.text(
        112.0,
        y,
        row["tag"],
        va="center",
        ha="left",
        fontsize=7.9,
        color=MUTED if row["severity"] != "pass" else TEAL,
    )

# Subtle horizontal group dividers between pass / complex / fail
n_pass = sev_counts.get("pass", 0)
n_complex = sev_counts.get("complex", 0)
for split_after in (n_pass, n_pass + n_complex):
    y_div = len(df) - split_after - 0.5
    ax.axhline(y_div, color=GRID, lw=1.0, ls="--", zorder=1)

ax.axvline(100, color=SPINE, lw=0.85, ls=":", zorder=1)
ax.set_yticks(y_pos)
ax.set_yticklabels(df["gene"], fontsize=8.2, family="monospace", color=SLATE)
ax.set_xlim(-3.5, 174.0)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_ylim(-0.8, len(df) - 0.1)
ax.set_xlabel("Buildability score (0–100; hollow ring indicates floor at 0)")
ax.xaxis.set_label_coords(0.30, -0.075)
ax.xaxis.grid(True)
ax.yaxis.grid(False)
# Truncate bottom spine cleanly at 100 so the annotation column sits in open whitespace
ax.spines["bottom"].set_bounds(0, 100)
ax.spines["left"].set_position(("data", -3.5))
ax.text(
    112.0,
    len(df) - 0.2,
    "Primary constraint triggers",
    fontsize=8.0,
    fontweight="bold",
    color=MUTED,
    va="bottom",
)

handles = [
    plt.Line2D(
        [0],
        [0],
        marker="o",
        color=TEAL,
        lw=2.2,
        ms=6,
        label=f"Pass (n={sev_counts.get('pass', 0)})",
    ),
    plt.Line2D(
        [0],
        [0],
        marker="o",
        color=AMBER,
        lw=2.2,
        ms=6,
        label=f"Complex warning (n={sev_counts.get('complex', 0)})",
    ),
    plt.Line2D(
        [0],
        [0],
        marker="o",
        color=CRIMSON,
        lw=2.2,
        ms=6,
        label=f"Hard fail (n={sev_counts.get('fail', 0)})",
    ),
]
ax.legend(
    handles=handles,
    loc="lower left",
    bbox_to_anchor=(-0.01, 1.015),
    ncol=3,
    handlelength=1.8,
    columnspacing=1.5,
)

fig.subplots_adjust(left=0.11, right=0.98, top=0.83, bottom=0.10)
_set_header(
    fig,
    "Buildability scores across the 20-construct synthetic benchmark",
    f"data/genes.fasta (n={len(df)}, seed=42): {sev_counts.get('pass', 0)} pass, "
    f"{sev_counts.get('complex', 0)} complex warnings, {sev_counts.get('fail', 0)} hard failures "
    f"({n_zero} constructs floor at 0)",
    x=0.025,
    y_title=0.975,
    y_sub=0.930,
)
fig.savefig(FIG / "buildability-by-gene.png", bbox_inches="tight", pad_inches=0.15)
plt.close(fig)

# ----------------------------------------------------------------------------
# 2. Violation classes (log-scale horizontal bars, severity-coded, prevalence)
# ----------------------------------------------------------------------------
VIOLATION_LABELS: dict[str, str] = {
    "GC_WINDOW_LOW": "50 bp GC window < 35%",
    "GC_WINDOW_HIGH": "50 bp GC window > 65%",
    "DIRECT_REPEAT": "Direct repeat (≥ 10 bp)",
    "TT_TERMINATOR": "Poly-A/T tract (≥ 5 bp)",
    "TANDEM_REPEAT": "Short tandem repeat (3–9 bp)",
    "HOMOPOLYMER_HARD": "Homopolymer run (≥ 14 bp)",
    "HOMOPOLYMER_WARN": "Homopolymer run (10–13 bp)",
    "TYPE_IIS_SITE": "Type IIS site (BsaI/BsmBI/SapI)",
    "SIGMA70_MINUS10": "E. coli σ70 −10 motif",
    "SIGMA70_MINUS35": "E. coli σ70 −35 motif",
    "SD_STRONG": "Shine-Dalgarno RBS motif",
    "HAIRPIN_5PRIME": "5' hairpin ΔG < −8.0 kcal/mol",
    "CCDB_HOMOLOGY": "CcdB homology seed",
}

codes = Counter()
genes_affected: Counter[str] = Counter()
code_severity: dict[str, Severity] = {}
for _nm, rep in reports.items():
    seen_here: set[str] = set()
    for v in rep.violations:
        codes[v.code] += 1
        code_severity[v.code] = v.severity
        seen_here.add(v.code)
    for c in seen_here:
        genes_affected[c] += 1

ordered_codes = [k for k, _ in codes.most_common()]
total_events = sum(codes.values())
n_genes = len(seqs)

fig, ax = plt.subplots(figsize=(8.8, 4.5))
y_v = np.arange(len(ordered_codes))[::-1]
bar_colors = [CRIMSON if code_severity[c] is Severity.FAIL else AMBER for c in ordered_codes]
vals = [codes[c] for c in ordered_codes]
pretty_labels = [VIOLATION_LABELS.get(c, c.replace("_", " ").title()) for c in ordered_codes]

ax.barh(y_v, vals, height=0.60, color=bar_colors, alpha=0.88, edgecolor="none", zorder=3)
ax.set_xscale("log")
ax.set_xlim(0.85, 2800)
ax.set_xticks([1, 3, 10, 30, 100, 300])
ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
ax.xaxis.set_minor_locator(mticker.NullLocator())
ax.spines["bottom"].set_bounds(0.85, 420)
ax.set_yticks(y_v)
ax.set_yticklabels(pretty_labels, fontsize=8.6, color=SLATE)
ax.set_xlabel("Violation occurrences across 20 constructs (log scale)")
ax.xaxis.set_label_coords(0.37, -0.115)
ax.xaxis.grid(True, which="major")
ax.yaxis.grid(False)

for y, c, val in zip(y_v, ordered_codes, vals, strict=True):
    share = 100.0 * val / total_events
    n_aff = genes_affected[c]
    tag_col = CRIMSON if code_severity[c] is Severity.FAIL else SLATE
    ax.text(
        val * 1.16,
        y,
        f"{val}  ({share:.1f}%, {n_aff}/{n_genes} genes)",
        va="center",
        ha="left",
        fontsize=8.2,
        color=tag_col,
        fontweight="bold" if code_severity[c] is Severity.FAIL else "normal",
    )

v_handles = [
    plt.Rectangle((0, 0), 1, 1, color=AMBER, alpha=0.88, label="Complex warning"),
    plt.Rectangle((0, 0), 1, 1, color=CRIMSON, alpha=0.88, label="Hard fail (reject)"),
]
ax.legend(handles=v_handles, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, handlelength=1.2)

fig.subplots_adjust(left=0.31, right=0.97, top=0.79, bottom=0.14)
_set_header(
    fig,
    "Synthesis constraint violations by class and severity",
    f"{total_events} total events across {n_genes} benchmark constructs (data/genes.fasta); "
    "sliding-window GC and repeats dominate event volume",
    x=0.02,
    y_title=0.97,
    y_sub=0.905,
)
fig.savefig(FIG / "violation-classes.png", bbox_inches="tight", pad_inches=0.15)
plt.close(fig)

# ----------------------------------------------------------------------------
# 3. CAI by host (horizontal paired dumbbell plot with +delta callouts)
# ----------------------------------------------------------------------------
hosts = ["ecoli", "yeast", "human"]
host_labels = [r"$\it{E.\ coli}$ K-12", r"$\it{S.\ cerevisiae}$", r"$\it{H.\ sapiens}$"]
protein = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR"
naive_cai: list[float] = []
opt_cai: list[float] = []
for h in hosts:
    naive_dna = "".join(CODON_TABLE[aa][0] for aa in protein)
    naive_cai.append(calculate_cai(naive_dna, h))
    res = optimize_codons(protein, host=h)
    assert translate(res.dna) == protein
    opt_cai.append(res.cai)

fig, ax = plt.subplots(figsize=(7.8, 3.9))
y_h = np.arange(len(hosts))[::-1]

for y, n_val, o_val in zip(y_h, naive_cai, opt_cai, strict=True):
    # Compute delta from the 3-decimal displayed values so mental arithmetic always matches
    delta = round(o_val, 3) - round(n_val, 3)
    ax.hlines(y, n_val, o_val, color=BLUE, lw=2.8, alpha=0.65, zorder=2)
    ax.scatter([n_val], [y], color=GRAY, edgecolor=MUTED, linewidths=1.1, s=78, zorder=4)
    ax.scatter([o_val], [y], color=BLUE, edgecolor="white", linewidths=0.9, s=88, zorder=5)

    # Naive value left of gray dot; optimized value right of blue dot
    ax.text(n_val - 0.015, y, f"{n_val:.3f}", va="center", ha="right", fontsize=8.5, color=MUTED)
    ax.text(
        o_val + 0.015,
        y,
        f"{o_val:.3f}",
        va="center",
        ha="left",
        fontsize=8.6,
        fontweight="bold",
        color=SLATE_DARK,
    )
    # Clean delta callout centered above the connecting segment
    mid = 0.5 * (n_val + o_val)
    ax.text(
        mid,
        y + 0.21,
        f"+{delta:.3f}",
        va="bottom",
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=TEAL,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.8),
    )

ax.set_yticks(y_h)
ax.set_yticklabels(host_labels, fontsize=9.3, color=SLATE)
ax.set_xlim(0.50, 1.06)
ax.set_ylim(-0.55, len(hosts) - 0.35)
ax.set_xticks([0.55, 0.65, 0.75, 0.85, 0.95, 1.00])
ax.set_xlabel("Codon Adaptation Index (CAI)")
ax.xaxis.grid(True)
ax.yaxis.grid(False)
ax.axvline(1.0, color=SPINE, lw=0.85, ls=":", zorder=1)

cai_handles = [
    plt.Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor=GRAY,
        markeredgecolor=MUTED,
        ms=7.5,
        label="Naive (first synonymous codon)",
    ),
    plt.Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor=BLUE,
        markeredgecolor="white",
        ms=8.0,
        label="Beam-search optimized (w = 32)",
    ),
]
ax.legend(
    handles=cai_handles,
    loc="lower left",
    bbox_to_anchor=(0.0, 1.02),
    ncol=2,
    handletextpad=0.4,
    columnspacing=1.4,
)

fig.subplots_adjust(left=0.17, right=0.96, top=0.77, bottom=0.16)
_set_header(
    fig,
    "Codon Adaptation Index gain across expression hosts",
    f"78 aa test protein ({len(protein) * 3} nt); "
    "100% amino-acid identity preserved across all hosts",
    x=0.025,
    y_title=0.97,
    y_sub=0.895,
)
fig.savefig(FIG / "cai-by-host.png", bbox_inches="tight", pad_inches=0.15)
plt.close(fig)

# ----------------------------------------------------------------------------
# 4. Optimizer scaling (dual panel: log-log runtime + speedup factor)
# ----------------------------------------------------------------------------
# Warmup tiny sequence so interpreter caches do not distort the 100 aa point
_warm = "ACDEFGHIKL"
_optimize_original(_warm, host="ecoli")
optimize_codons(_warm, host="ecoli")

lengths = [100, 200, 300, 500, 800]
before_ms: list[float] = []
after_ms: list[float] = []
for n in lengths:
    prot = ("ACDEFGHIKLMNPQRSTVWY" * 50)[:n]
    # Take fastest of 2 runs for short lengths (<=300 aa) and gc.collect() before each call
    # so Python GC pauses do not distort the measured scaling curve.
    n_rep = 2 if n <= 300 else 1
    orig_runs = []
    curr_runs = []
    for _ in range(n_rep):
        gc.collect()
        t0 = time.perf_counter()
        _optimize_original(prot, host="ecoli")
        orig_runs.append((time.perf_counter() - t0) * 1000.0)
        gc.collect()
        t0 = time.perf_counter()
        optimize_codons(prot, host="ecoli")
        curr_runs.append((time.perf_counter() - t0) * 1000.0)
    before_ms.append(min(orig_runs))
    after_ms.append(min(curr_runs))

speedups = [b / a for b, a in zip(before_ms, after_ms, strict=True)]
slope_orig = float(np.polyfit(np.log(lengths), np.log(before_ms), 1)[0])
slope_curr = float(np.polyfit(np.log(lengths), np.log(after_ms), 1)[0])

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(9.2, 4.1), gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.28}
)

# Panel A: log-log runtime
ax1.plot(
    lengths,
    before_ms,
    "o-",
    color=CRIMSON,
    lw=2.1,
    ms=5.8,
    label="Original (prefix rebuild)",
    zorder=4,
)
ax1.plot(
    lengths,
    after_ms,
    "s-",
    color=TEAL,
    lw=2.1,
    ms=5.5,
    label="Current (incremental state)",
    zorder=4,
)
ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xticks(lengths)
ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
ax1.set_xlim(70, 1060)
ax1.set_ylim(min(after_ms) * 0.42, max(before_ms) * 2.8)
ax1.set_xlabel("Protein length (amino acids, log scale)")
ax1.set_ylabel("Wall-clock runtime (ms, log scale)")
ax1.set_title("A. Runtime scaling", loc="left", fontsize=9.5, fontweight="bold", color=SLATE, pad=8)

# Endpoint labels placed cleanly in empty space above/below anchors
ax1.annotate(
    _format_ms(before_ms[0]),
    xy=(lengths[0], before_ms[0]),
    xytext=(0, 11),
    textcoords="offset points",
    ha="center",
    fontsize=7.9,
    color=CRIMSON,
    fontweight="bold",
)
ax1.annotate(
    _format_ms(before_ms[-1]),
    xy=(lengths[-1], before_ms[-1]),
    xytext=(0, 10),
    textcoords="offset points",
    ha="center",
    fontsize=8.0,
    color=CRIMSON,
    fontweight="bold",
)
ax1.annotate(
    _format_ms(after_ms[0]),
    xy=(lengths[0], after_ms[0]),
    xytext=(0, -15),
    textcoords="offset points",
    ha="center",
    fontsize=7.9,
    color=TEAL,
    fontweight="bold",
)
ax1.annotate(
    _format_ms(after_ms[-1]),
    xy=(lengths[-1], after_ms[-1]),
    xytext=(0, -16),
    textcoords="offset points",
    ha="center",
    fontsize=8.0,
    color=TEAL,
    fontweight="bold",
)

# Empirical slope callouts placed in clear whitespace away from data lines
ax1.text(
    265,
    before_ms[2] * 2.15,
    f"slope {slope_orig:.2f} (~O(n²))",
    fontsize=8.0,
    color=CRIMSON,
    ha="center",
    va="bottom",
)
ax1.text(
    340,
    after_ms[2] * 0.44,
    f"slope {slope_curr:.2f} (~O(n))",
    fontsize=8.0,
    color=TEAL,
    ha="center",
    va="top",
)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.95)

# Panel B: Speedup factor
ax2.plot(lengths, speedups, "o-", color=BLUE, lw=2.1, ms=5.8, zorder=4)
ax2.fill_between(lengths, 0, speedups, color=BLUE, alpha=0.10, zorder=2)
ax2.set_xticks(lengths)
ax2.set_xlim(30, 880)
ax2.set_ylim(0, max(speedups) * 1.24)
ax2.set_xlabel("Protein length (amino acids)")
ax2.set_ylabel("Speedup factor (original / current)")
ax2.set_title(
    "B. Measured speedup", loc="left", fontsize=9.5, fontweight="bold", color=SLATE, pad=8
)

for n_len, sp in zip(lengths, speedups, strict=True):
    dx = 8 if n_len == 100 else (-8 if n_len in (200, 300, 500) else 0)
    dy = 10 if n_len == 100 else 8
    ax2.annotate(
        f"{sp:.1f}×" if sp < 40 else f"{sp:.0f}×",
        xy=(n_len, sp),
        xytext=(dx, dy),
        textcoords="offset points",
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=SLATE_DARK,
    )

fig.subplots_adjust(left=0.09, right=0.97, top=0.77, bottom=0.15)
_set_header(
    fig,
    "Codon optimizer runtime scaling: prefix rebuild vs. incremental state",
    f"Identical synthetic proteins (E. coli, beam width w=32); "
    f"{_format_ms(before_ms[-1])} → {_format_ms(after_ms[-1])} "
    f"({speedups[-1]:.0f}× speedup) at 800 aa",
    x=0.02,
    y_title=0.97,
    y_sub=0.90,
)
fig.savefig(FIG / "optimizer-scaling.png", bbox_inches="tight", pad_inches=0.15)
plt.close(fig)

# ----------------------------------------------------------------------------
# 5. Classifier ROC + 20-seed sampling spread (dual panel)
# ----------------------------------------------------------------------------
bench = pd.read_csv(ROOT / "data" / "benchmark.csv")
model = train_model(ROOT / "data" / "benchmark.csv", seed=42)
X = bench[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
y = bench["label"].to_numpy(dtype=np.int64)
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

tr_proba = model.model.predict_proba(X_tr)[:, 1]
va_proba = model.model.predict_proba(X_va)[:, 1]
fpr_tr, tpr_tr, _ = roc_curve(y_tr, tr_proba)
fpr_va, tpr_va, _ = roc_curve(y_va, va_proba)

# Compute 20 stratified 75/25 resamples on benchmark.csv for a smooth ROC uncertainty envelope
fpr_grid = np.linspace(0.0, 1.0, 200)
resample_tprs: list[np.ndarray] = []
resample_val_aucs: list[float] = []
resample_train_aucs: list[float] = []
sss = StratifiedShuffleSplit(n_splits=20, test_size=0.25, random_state=42)
for split_i, (tr_idx, va_idx) in enumerate(sss.split(X, y)):
    clf = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=25,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        random_state=split_i,
    )
    clf.fit(X[tr_idx], y[tr_idx])
    p_tr = clf.predict_proba(X[tr_idx])[:, 1]
    p_va = clf.predict_proba(X[va_idx])[:, 1]
    resample_train_aucs.append(float(roc_auc_score(y[tr_idx], p_tr)))
    resample_val_aucs.append(float(roc_auc_score(y[va_idx], p_va)))
    f_i, t_i, _ = roc_curve(y[va_idx], p_va)
    interp_t = np.interp(fpr_grid, f_i, t_i)
    interp_t[0] = 0.0
    resample_tprs.append(interp_t)

tpr_lo = np.percentile(resample_tprs, 5, axis=0)
tpr_hi = np.percentile(resample_tprs, 95, axis=0)

# Load 20-seed end-to-end sweep if present (scripts/seed_sweep.py); otherwise use resamples
sweep_path = ROOT / "out" / "seed_sweep.json"
if sweep_path.exists():
    sweep_data = json.loads(sweep_path.read_text(encoding="utf-8"))
    sweep_train = np.array([r["train_auc"] for r in sweep_data["results"]], dtype=float)
    sweep_val = np.array([r["val_auc"] for r in sweep_data["results"]], dtype=float)
    sweep_label = "20 independent seeds (seed_sweep.py)"
else:
    sweep_train = np.array(resample_train_aucs, dtype=float)
    sweep_val = np.array(resample_val_aucs, dtype=float)
    sweep_label = "20 stratified splits (benchmark.csv)"

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(9.2, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28}
)

# Panel A: ROC curves
ax1.fill_between(
    fpr_grid, tpr_lo, tpr_hi, color=BLUE, alpha=0.13, label="Val 5th–95th pct (20 splits)", zorder=2
)
ax1.plot(
    fpr_tr,
    tpr_tr,
    color=SLATE,
    lw=1.7,
    ls="--",
    label=f"Train (n={len(y_tr):,}, AUC = {model.train_auc:.3f})",
    zorder=3,
)
ax1.plot(
    fpr_va,
    tpr_va,
    color=BLUE,
    lw=2.2,
    label=f"Validation (n={len(y_va):,}, AUC = {model.val_auc:.3f})",
    zorder=4,
)
ax1.plot([0, 1], [0, 1], ls=":", color=GRAY, lw=1.1, label="Chance (AUC = 0.500)", zorder=1)
ax1.set_xlim(-0.02, 1.02)
ax1.set_ylim(-0.02, 1.02)
ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax1.set_xlabel("False positive rate")
ax1.set_ylabel("True positive rate")
ax1.set_title(
    "A. Benchmark split ROC (seed=42)",
    loc="left",
    fontsize=9.5,
    fontweight="bold",
    color=SLATE,
    pad=8,
)
ax1.legend(
    loc="lower right",
    frameon=True,
    facecolor="white",
    edgecolor=GRID,
    framealpha=0.96,
    fontsize=7.9,
)

# Panel B: Cross-seed Train vs Val AUC distribution
rng_j = np.random.default_rng(7)
jit_tr = rng_j.uniform(-0.11, 0.11, size=len(sweep_train))
jit_va = rng_j.uniform(-0.11, 0.11, size=len(sweep_val))

p2_5, p97_5 = float(np.percentile(sweep_val, 2.5)), float(np.percentile(sweep_val, 97.5))
ax2.axhspan(p2_5, p97_5, color=BLUE, alpha=0.08, zorder=1)
ax2.scatter(
    np.zeros_like(sweep_train) + jit_tr, sweep_train, color=SLATE, alpha=0.45, s=26, zorder=3
)
ax2.scatter(np.ones_like(sweep_val) + jit_va, sweep_val, color=BLUE, alpha=0.60, s=28, zorder=3)

# Mean +/- 1 SD errorbars
tr_mean, tr_sd = float(sweep_train.mean()), float(sweep_train.std(ddof=1))
va_mean, va_sd = float(sweep_val.mean()), float(sweep_val.std(ddof=1))
ax2.errorbar(
    [0.0], [tr_mean], yerr=[tr_sd], fmt="D", color=SLATE_DARK, ms=6.2, lw=1.8, capsize=4, zorder=5
)
ax2.errorbar(
    [1.0], [va_mean], yerr=[va_sd], fmt="D", color=BLUE, ms=6.2, lw=1.8, capsize=4, zorder=5
)

# Highlight benchmark.csv seed=42 single split
ax2.scatter(
    [0.0, 1.0],
    [model.train_auc, model.val_auc],
    marker="*",
    s=135,
    color=AMBER,
    edgecolor=SLATE_DARK,
    linewidths=0.6,
    zorder=6,
    label="benchmark.csv (seed=42)",
)

ax2.text(
    0.0,
    max(float(sweep_train.max()), model.train_auc) + 0.015,
    f"{tr_mean:.3f} ± {tr_sd:.3f}",
    ha="center",
    va="bottom",
    fontsize=8.2,
    fontweight="bold",
    color=SLATE_DARK,
)
ax2.text(
    1.0,
    float(sweep_val.max()) + 0.015,
    f"{va_mean:.3f} ± {va_sd:.3f}",
    ha="center",
    va="bottom",
    fontsize=8.2,
    fontweight="bold",
    color=BLUE,
)
ax2.annotate(
    f"seed=42 val: {model.val_auc:.3f}\n(lower tail of 95% band)",
    xy=(1.0, model.val_auc),
    xytext=(0.45, 0.675),
    ha="center",
    va="top",
    fontsize=7.7,
    color="#92400E",
    arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0, connectionstyle="arc3,rad=0.12"),
)

ax2.set_xlim(-0.45, 1.45)
ax2.set_ylim(0.60, 0.94)
ax2.set_xticks([0.0, 1.0])
ax2.set_xticklabels(["Train AUC", "Held-out Val AUC"], fontsize=8.8, color=SLATE)
ax2.set_ylabel("ROC AUC")
ax2.xaxis.grid(False)
ax2.yaxis.grid(True)
ax2.set_title(f"B. {sweep_label}", loc="left", fontsize=9.2, fontweight="bold", color=SLATE, pad=8)
ax2.legend(
    loc="lower left", frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.96, fontsize=7.8
)

fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.14)
_set_header(
    fig,
    "Buildability classifier discrimination and cross-seed stability",
    f"Regularized HistGradientBoosting (24 features, n={len(bench):,}, 8% synthetic label noise); "
    f"20-seed val AUC = {va_mean:.3f} ± {va_sd:.3f} "
    f"(range {sweep_val.min():.3f}–{sweep_val.max():.3f})",
    x=0.02,
    y_title=0.97,
    y_sub=0.905,
)
fig.savefig(FIG / "classifier-roc.png", bbox_inches="tight", pad_inches=0.15)
plt.close(fig)

print(f"figures written to {FIG}")
print(f"severity: {sev_counts}")
print(f"runtime_orig_ms: {dict(zip(lengths, [round(b, 1) for b in before_ms], strict=True))}")
print(f"runtime_curr_ms: {dict(zip(lengths, [round(a, 1) for a in after_ms], strict=True))}")
print(f"speedup: {dict(zip(lengths, [round(s, 1) for s in speedups], strict=True))}")
print(f"slopes: orig={slope_orig:.2f} curr={slope_curr:.2f}")
print(f"cai: naive={[round(c, 3) for c in naive_cai]} opt={[round(c, 3) for c in opt_cai]}")
print(f"val_auc={model.val_auc:.4f} train_auc={model.train_auc:.4f}")
print(
    f"sweep_val: mean={va_mean:.4f} sd={va_sd:.4f} "
    f"min={sweep_val.min():.4f} max={sweep_val.max():.4f}"
)
print(f"violations: {dict(codes.most_common())}")
