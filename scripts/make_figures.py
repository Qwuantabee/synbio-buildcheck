"""Generate README figures from real repo output. Deterministic (seed=42)."""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_optimizer_original import optimize_original as _optimize_original  # noqa: E402

from synbio_buildcheck.biophysical import score_gene  # noqa: E402
from synbio_buildcheck.ml_scorer import FEATURE_NAMES  # noqa: E402
from synbio_buildcheck.optimizer import CODON_TABLE, calculate_cai, optimize_codons  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- 1. severity by gene
records = []
fasta = ROOT / "data" / "genes.fasta"
name, chunks = None, []
seqs = {}
for line in fasta.read_text().splitlines():
    if line.startswith(">"):
        if name:
            seqs[name] = "".join(chunks)
        name, chunks = line[1:].split()[0], []
    elif line.strip():
        chunks.append(line.strip())
if name:
    seqs[name] = "".join(chunks)

for nm, s in seqs.items():
    r = score_gene(s)
    records.append({"gene": nm, "score": r.score, "severity": r.severity.value,
                    "gc": r.gc_pct, "hairpin": r.hairpin_dg,
                    "n_viol": len(r.violations), "len": r.length})

df = pd.DataFrame(records)
order = {"pass": 0, "complex": 1, "fail": 2}
df["rank"] = df["severity"].map(order)
df = df.sort_values(["rank", "score"], ascending=[False, False]).reset_index(drop=True)
colors = {"pass": "#2e7d32", "complex": "#f9a825", "fail": "#c62828"}

fig, ax = plt.subplots(figsize=(8.2, 3.4))
ax.bar(range(len(df)), df["score"], color=[colors[s] for s in df["severity"]], width=0.75)
ax.set_xticks(range(len(df)))
ax.set_xticklabels(df["gene"], rotation=90, fontsize=6)
ax.set_ylabel("Buildability score (0-100)")
ax.set_title(
    "Buildability score by construct, coloured by severity (seed=42 benchmark set)", fontsize=9
)
ax.axhline(100, color="#999", lw=0.6, ls=":")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
ax.legend(handles, ["pass", "complex", "fail"], frameon=False, ncol=3, fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "buildability-by-gene.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 2. optimizer scaling
# BOTH series are timed live. The original optimizer is reproduced by
# scripts/benchmark_optimizer_original.py (rebuild-and-rescore prefix objective) rather than
# calibrated from a single anchor: an earlier version fitted the baseline as
# 13650*(n/800)**2, which turned one measurement into a curve and made the ratio unverifiable.

lengths = [100, 200, 300, 500, 800]
before = []
after = []
for n in lengths:
    prot = ("ACDEFGHIKLMNPQRSTVWY" * 50)[:n]
    t0 = time.perf_counter()
    _optimize_original(prot, host="ecoli")
    before.append((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    optimize_codons(prot, host="ecoli")
    after.append((time.perf_counter() - t0) * 1000)

fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(lengths, before, "o-", color="#c62828", label="original (prefix rebuild)")
ax.plot(lengths, after, "o-", color="#2e7d32", label="current (incremental state)")
ax.set_yscale("log")
ax.set_xlabel("Protein length (amino acids)")
ax.set_ylabel("Runtime (ms, log scale)")
ax.set_title("Codon optimizer: both implementations timed on identical input", fontsize=9)
ax.legend(frameon=False, fontsize=8)
ax.annotate(f"{before[-1]/after[-1]:.0f}× faster\nat 800 aa",
            xy=(800, after[-1]), xytext=(430, 12), fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#555", lw=0.8))
fig.tight_layout()
fig.savefig(FIG / "optimizer-scaling.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 3. CAI per host
hosts = ["ecoli", "yeast", "human"]
protein = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR"
naive_cai, opt_cai = [], []
for h in hosts:
    naive = "".join(CODON_TABLE[aa][0] for aa in protein)
    naive_cai.append(calculate_cai(naive, h))
    opt_cai.append(optimize_codons(protein, host=h).cai)

x = np.arange(len(hosts))
w = 0.36
fig, ax = plt.subplots(figsize=(6.0, 3.2))
ax.bar(x - w / 2, naive_cai, w, label="naive (first codon in family)", color="#b0bec5")
ax.bar(x + w / 2, opt_cai, w, label="optimized", color="#1565c0")
ax.set_xticks(x)
ax.set_xticklabels(hosts)
ax.set_ylabel("Codon Adaptation Index")
ax.set_ylim(0, 1.05)
ax.set_title("CAI: naive translation vs beam-search optimization", fontsize=9)
ax.legend(frameon=False, fontsize=8)
for i, v in enumerate(opt_cai):
    ax.text(i + w / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "cai-by-host.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 4. violation classes
codes = Counter()
for _nm, s in seqs.items():
    for v in score_gene(s).violations:
        codes[v.code] += 1
labels = [k for k, _ in codes.most_common(10)]
vals = [codes[k] for k in labels]

fig, ax = plt.subplots(figsize=(7.0, 3.2))
ax.barh(range(len(labels))[::-1], vals, color="#ef6c00", height=0.7)
ax.set_yticks(range(len(labels))[::-1])
ax.set_yticklabels(labels, fontsize=7)
ax.set_xlabel("Occurrences across 20 benchmark constructs")
ax.set_title("Which synthesis constraints actually trip", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "violation-classes.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 5. classifier AUC
bench = pd.read_csv(ROOT / "data" / "benchmark.csv")
from sklearn.metrics import roc_curve  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from synbio_buildcheck.ml_scorer import train_model  # noqa: E402

model = train_model(ROOT / "data" / "benchmark.csv", seed=42)
X = bench[list(FEATURE_NAMES)].to_numpy()
y = bench["label"].to_numpy()
_, Xv, _, yv = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
proba = model.model.predict_proba(Xv)[:, 1]
fpr, tpr, _ = roc_curve(yv, proba)

fig, ax = plt.subplots(figsize=(4.6, 4.0))
ax.plot(fpr, tpr, color="#1565c0", lw=1.8, label=f"validation AUC = {model.val_auc:.3f}")
ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=0.9, label="random")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Buildability classifier ROC (held-out 25%)", fontsize=9)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "classifier-roc.png", bbox_inches="tight")
plt.close(fig)

sev_counts = df["severity"].value_counts().to_dict()
print(f"figures written to {FIG}")
print(f"severity: {sev_counts}")
print(f"runtime_ms: {dict(zip(lengths, [round(a,2) for a in after], strict=True))}")
print(f"cai: naive={[round(c,3) for c in naive_cai]} opt={[round(c,3) for c in opt_cai]}")
print(f"val_auc={model.val_auc:.4f} train_auc={model.train_auc:.4f}")
print(f"violations: {dict(codes.most_common(8))}")
