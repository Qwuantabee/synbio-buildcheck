"""Seed sweep for the buildability classifier's reported val_auc.

The README claims val_auc ~= 0.72 at 8% label noise, but that figure comes from a
single split at seed=42. This script repeats the whole generate/write/train cycle
over 20 seeds and reports the spread, so the claim can be judged against its own
sampling distribution.

Usage (from the repo root):
    PYTHONPATH=src python scripts/seed_sweep.py
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from synbio_buildcheck.ml_scorer import generate_training_set, train_model

SEEDS = list(range(20))
N = 2000
LABEL_NOISE = 0.08
OUT_PATH = Path(__file__).resolve().parents[1] / "out" / "seed_sweep.json"


def main() -> None:
    records: list[dict[str, float | int]] = []
    val_aucs: list[float] = []

    with tempfile.TemporaryDirectory(prefix="seed_sweep_") as tmpdir:
        for seed in SEEDS:
            df = generate_training_set(n=N, seed=seed, label_noise=LABEL_NOISE)
            csv_path = os.path.join(tmpdir, f"train_{seed}.csv")
            df.to_csv(csv_path, index=False)

            model = train_model(csv_path, seed=seed)
            records.append(
                {
                    "seed": seed,
                    "train_auc": float(model.train_auc),
                    "val_auc": float(model.val_auc),
                }
            )
            val_aucs.append(float(model.val_auc))
            print(
                f"seed={seed:2d} train_auc={model.train_auc:.4f} "
                f"val_auc={model.val_auc:.4f}",
                flush=True,
            )

    arr = np.asarray(val_aucs, dtype=np.float64)
    summary = {
        "n_seeds": len(arr),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p2_5": float(np.percentile(arr, 2.5)),
        "p97_5": float(np.percentile(arr, 97.5)),
        "median": float(np.median(arr)),
        "claim": 0.72,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {"n": N, "label_noise": LABEL_NOISE, "results": records, "summary": summary}
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    print("\nsummary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"\nwrote {OUT_PATH}")


if __name__ == "__main__":
    main()
