"""Refit fill intensities from cached tapes and rewrite intensity.csv."""

from pathlib import Path

import numpy as np
import pandas as pd

from quotecraft.config import DAYS
from quotecraft.models.intensity import fit_buckets
from quotecraft.run import _exposures

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "results" / "cache"
KEEP = (
    "quote_ts", "quote_sym", "fair", "quote_bid", "quote_ask", "quote_dte",
    "logm", "trade_ts", "trade_sym", "trade_side",
)


def main() -> None:
    parts = []
    for day in DAYS:
        print(f"exposure {day}", flush=True)
        loaded = np.load(CACHE / f"{day}.npz", allow_pickle=True)
        tape = {k: loaded[k] for k in KEEP}
        n_sym = int(tape["quote_sym"].max()) + 1 if len(tape["quote_sym"]) else 0
        tape["symbols"] = np.empty(n_sym, dtype=object)
        parts.append(_exposures(tape))
        del loaded, tape
    rows = fit_buckets(
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[3] for p in parts]) if any(len(p[3]) for p in parts) else np.zeros(0),
        np.concatenate([p[2] for p in parts]),
        np.concatenate([p[4] for p in parts]) if any(len(p[4]) for p in parts) else np.zeros(0, np.int16),
    )
    out = ROOT / "results" / "intensity.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
