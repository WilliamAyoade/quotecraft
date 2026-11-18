"""Time one cached day: fair coverage, tape build, and one simulation."""

from pathlib import Path
import time

import numpy as np

from quotecraft.config import PRIOR_SPOT_VOL, PRIOR_VOL_OF_VOL
from quotecraft.data.events import build_tape
from quotecraft.sim.engine import simulate


def log(msg: str) -> None:
    print(msg, flush=True)
    path = Path.home() / "quotecraft" / "work.log"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def main() -> None:
    day = "2025-01-01"
    log(f"PC is working: timing {day} (tape build, then one simulation)")
    var = np.array([1e-8, 1e-6, 1e-6, 1e-5])
    t0 = time.perf_counter()
    tape = build_tape(day, var, PRIOR_SPOT_VOL, PRIOR_VOL_OF_VOL)
    built = time.perf_counter() - t0
    fair = tape["fair"]
    frac = float(np.isfinite(fair).mean()) if len(fair) else 0.0
    log(
        f"  built {day} in {built:.1f}s quotes {len(fair):,} fair {frac:.3f} "
        f"smile_err {float(tape['smile_err'][0]):.4f} half {float(tape['smile_half'][0]):.4f}"
    )
    t1 = time.perf_counter()
    res = simulate(tape, 0, 0.001, 0.1, 2.0, 50, [])
    sim_s = time.perf_counter() - t1
    rate = res["events"] / sim_s if sim_s else 0.0
    log(
        f"  sim {day} in {sim_s:.1f}s events {res['events']:,} {rate:.0f}/s "
        f"fills {res['fills']} pnl {res['equity']:.2f}"
    )


if __name__ == "__main__":
    main()
