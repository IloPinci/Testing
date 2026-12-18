"""
check_backend_equivalence.py — B2 gate: --backend chunk == --backend select_action
----------------------------------------------------------------------------------
The whole campaign runs --backend chunk, whose per-timestep postprocessing
(zeroshot_eval.SmolVLAAgent._chunk applies the postprocessor to chunk[:, t, :])
diverges from the reference select_action path if the installed lerobot's
postprocessor does anything non-element-wise (temporal smoothing, batch
statistics). Before the sweep, run ONE real GPU pilot per horizon, then run
this gate. It is a written gate, not a habit:

    python zeroshot_eval.py $COMMON --n_action_steps 10 --backend chunk \\
        --n 5 --episodes 0-4 --out runs/pilot/k10/chunk.csv --overwrite
    python zeroshot_eval.py $COMMON --n_action_steps 10 --backend select_action \\
        --n 5 --episodes 0-4 --out runs/pilot/k10/sel.csv --overwrite
    python check_backend_equivalence.py runs/pilot/k10/chunk.csv runs/pilot/k10/sel.csv

Notes:
  * Run the two backends in SEPARATE PROCESSES with the same --seed and the
    same matched set (the commands above do exactly that).
  * Equivalence is only expected for identical seeds.
  * Repeat for every horizon k in $HORIZONS (10 and 50).
  * If it fails, replace per-step postprocessing with one batched
    postprocessor call over the whole chunk, then re-run the pilot: the
    reference path's noise/stream behaviour changes too.

Compares per episode: success_strict, success_carry, failure_mode, steps.
Exit code 0 = identical, 1 = mismatch.
"""
from __future__ import annotations

import argparse
import csv
import sys

FIELDS = ("success_strict", "success_carry", "failure_mode", "steps")


def load(path: str) -> dict[int, dict]:
    with open(path) as f:
        return {int(r["episode"]): r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chunk_csv", help="CSV of the --backend chunk pilot run")
    ap.add_argument("select_csv", help="CSV of the --backend select_action pilot run")
    args = ap.parse_args()

    chunk, sel = load(args.chunk_csv), load(args.select_csv)
    problems = []
    if set(chunk) != set(sel):
        problems.append(f"episode sets differ: only-chunk={sorted(set(chunk) - set(sel))} "
                        f"only-select={sorted(set(sel) - set(chunk))}")
    for ep in sorted(set(chunk) & set(sel)):
        for field in FIELDS:
            a, b = chunk[ep].get(field), sel[ep].get(field)
            if a != b:
                problems.append(f"ep {ep}: {field}: chunk={a} select_action={b}")

    if problems:
        print(f"[FAIL] {args.chunk_csv} vs {args.select_csv}: {len(problems)} mismatch(es)")
        for p in problems[:20]:
            print(f"  - {p}")
        print("[FAIL] The chunk backend is NOT equivalent to select_action on this "
              "lerobot version. Do NOT start the sweep. Replace the per-timestep "
              "postprocessor application in _chunk with one batched call over the "
              "whole chunk, re-run the pilot for both backends, and gate again.")
        sys.exit(1)

    print(f"[ok] {len(chunk)} episodes: chunk == select_action on {', '.join(FIELDS)}. "
          f"Gate passed for this horizon; repeat for every k in $HORIZONS.")


if __name__ == "__main__":
    main()
