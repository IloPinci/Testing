"""
calibrate_reach_radius.py — B6: freeze reach_radius from the oracle calibration
-------------------------------------------------------------------------------
MetricConfig.reach_radius (default 0.04) must be calibrated on ORACLE rollouts
BEFORE the campaign and then frozen: calibrating after collecting eval data
makes the reached_raw latch and the min_grasp_dist ECDF figures inconsistent
with the threshold used in the run summaries. reach_radius is part of
metric_config in analyze_paper.MUST_MATCH, so a per-run --reach_radius override
would split the campaign — keep ONE value for everything.

Calibrate on the NOMINAL oracle run only (oracle_feasibility.py on nominal);
run the scene-perturbed oracle conditions afterwards just to confirm that the
oracle's reach-rate drops are physical.

    python oracle_feasibility.py --matched_eval_set $MATCH --n 100 \\
        --out runs/pilot/oracle/nominal.csv
    python calibrate_reach_radius.py runs/pilot/oracle/nominal.csv --margin 0.005
    python calibrate_reach_radius.py runs/pilot/oracle/nominal.csv --margin 0.005 --apply

--apply rewrites the MetricConfig default in episode_metrics.py AND the frozen
table in tests/test_static.py (F1) in one step, so the two cannot drift. Do it
in the same commit and note the calibrated value in the protocol. Never pass
--reach_radius per-run.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def p95_min_grasp_dist(csv_path: Path) -> float:
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    vals = [float(r["oracle_min_grasp_dist"]) for r in rows]
    if not vals:
        sys.exit(f"[error] {csv_path} has no rows.")
    return float(np_p95(vals))


def np_p95(vals: list[float]) -> float:
    import numpy as np
    return float(np.percentile(vals, 95))


def apply(value: float):
    em_path = HERE / "episode_metrics.py"
    ts_path = HERE / "tests" / "test_static.py"
    txt = em_path.read_text()
    new = f"{value:.4f}"
    txt2, n1 = re.subn(r"(reach_radius:\s*float\s*=\s*)0\.\d+", rf"\g<1>{new}", txt)
    if n1 != 1:
        sys.exit(f"[error] expected exactly one MetricConfig reach_radius default in "
                 f"{em_path.name}, found {n1}; update it by hand.")
    ts_txt = ts_path.read_text()
    ts_txt2, n2 = re.subn(r'("reach_radius":\s*)0\.\d+', rf"\g<1>{new}", ts_txt)
    if n2 != 1:
        sys.exit(f"[error] expected exactly one frozen reach_radius in "
                 f"tests/test_static.py F1, found {n2}; update it by hand.")
    em_path.write_text(txt2)
    ts_path.write_text(ts_txt2)
    print(f"[ok] froze reach_radius = {new} in episode_metrics.py (default) and "
          f"tests/test_static.py (F1 frozen table). Commit BOTH together and note "
          f"the calibrated value in the protocol; do not pass --reach_radius per-run.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("oracle_csvs", nargs="+",
                    help="oracle_feasibility.py output CSV(s). The FIRST one must be "
                         "the NOMINAL run (calibration source); the rest are reported "
                         "for the physical-drop confirmation only.")
    ap.add_argument("--margin", type=float, default=0.005,
                    help="Safety margin added to the nominal p95 (m). Default 5 mm.")
    ap.add_argument("--apply", action="store_true",
                    help="Freeze the calibrated value into episode_metrics.py and "
                         "tests/test_static.py.")
    a = ap.parse_args()

    paths = [Path(p) for p in a.oracle_csvs]
    nominal_p95 = p95_min_grasp_dist(paths[0])
    recommended = round(nominal_p95 + a.margin, 4)
    print(f"[info] nominal oracle p95(min_grasp_dist) = {nominal_p95:.4f} m "
          f"({paths[0]})")
    for extra in paths[1:]:
        print(f"[info] p95 under {extra.stem}: {p95_min_grasp_dist(extra):.4f} m "
              f"(confirmation only — higher values here should reflect physical "
              f"obstruction, not be folded into the threshold)")
    print(f"[recommended] reach_radius = {recommended:.4f} m "
          f"(p95 + {a.margin:.3f} m margin)")
    cur = float(re.search(r"reach_radius:\s*float\s*=\s*(0\.\d+)",
                          (HERE / "episode_metrics.py").read_text()).group(1))
    if abs(cur - recommended) < 1e-9:
        print("[ok] MetricConfig default already equals the recommendation.")
    elif a.apply:
        apply(recommended)
    else:
        print(f"[warn] current default is {cur:.4f}. Re-run with --apply to freeze "
              f"{recommended:.4f} into episode_metrics.py and tests/test_static.py.")


if __name__ == "__main__":
    main()
