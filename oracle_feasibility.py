"""
oracle_feasibility.py
---------------------
Control experiment: is the task still SOLVABLE under a scene perturbation?

Runs the privileged scripted oracle (oracle_direct.SO101Oracle, which uses
ground-truth cube/target poses and no cameras) on the same matched initial
states the policy is evaluated on. If the oracle's success drops under, e.g.,
--spheres two_flanking, part of the policy's drop there is physical
obstruction, not a perception failure. Camera perturbations cannot affect
the oracle, so this is only meaningful for scene perturbations (spheres,
cube position, cube colour).

    python oracle_feasibility.py --matched_eval_set $MATCH --n 100 \\
        --spheres two_flanking --out runs/paper-v2/oracle/sph-2flank.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zeroshot_eval as ze  # noqa: E402  (scene construction + reset, identical to the eval)
from episode_metrics import EpisodeMonitor, MetricConfig, sphere_geometry
from scene_params import (ScenePerturbation, SPHERE_PRESETS, CUBE_POSITIONS,  # noqa: E402
                          CUBE_COLORS, NOMINAL_PERTURBATION)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matched_eval_set", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0, help="oracle waypoint-noise seed")
    ap.add_argument("--spheres", default="none", choices=list(SPHERE_PRESETS))
    ap.add_argument("--cube_pos", default=None, choices=[None] + list(CUBE_POSITIONS))
    ap.add_argument("--cube_color", default="red", choices=list(CUBE_COLORS))
    ap.add_argument("--reach_radius", type=float, default=MetricConfig.reach_radius)
    ap.add_argument("--xml", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from oracle_direct import SO101Oracle, OracleConfig
    _setup = ze._setup

    scene_p = ScenePerturbation(cube_color=a.cube_color, cube_position_preset=a.cube_pos,
                                spheres=SPHERE_PRESETS[a.spheres])
    
    md = json.loads(Path(a.matched_eval_set).read_text())
    pairs = md["cube_target_pairs"]
    computed_hash = hashlib.sha256(
        json.dumps(pairs, sort_keys=True).encode()
    ).hexdigest()[:16]
    if md.get("content_hash") and computed_hash != md["content_hash"]:
        sys.exit(f"[error] {a.matched_eval_set} content_hash mismatch.")
    if a.n > len(pairs):
        sys.exit(f"[error] --n {a.n} exceeds the matched set's {len(pairs)} episodes.")
    spawns = ze.resolve_spawns(a.n, scene_p, pairs, seed=42)

    xml = a.xml or str((ze._script_dir / ".." / "so101_arm" / "so101_new_calib.xml").resolve())
    (scene, so101, cube, target_zone, spheres, _, _, _, th) = ze.build_scene(
        xml, NOMINAL_PERTURBATION, scene_p, with_witness=False, with_probe=False)
    
    oracle = SO101Oracle(so101, scene, cameras=None, cfg=OracleConfig(), seed=a.seed)
    cfg = MetricConfig(reach_radius=a.reach_radius, policy_dt=ze.POLICY_DT)
    orig_step = scene.step

    def sub_goals(robot, c, tz, h, latch=None):
        return _setup.check_sub_goals(robot, c, tz, h, _latch=latch)

    rows = []
    for ep in range(a.n):
        cxy, txy = spawns[ep]
        cube_speed_step0 = ze.reset_episode(scene, so101, cube, target_zone, th,
                                            cxy, txy, scene_p, spheres)

        monitor = EpisodeMonitor(th, cfg)
        target_p = ze._np(target_zone.get_pos())
        sim_steps = 0

        def monitored_step(*args, **kwargs):
            nonlocal sim_steps
            res = orig_step(*args, **kwargs)
            sim_steps += 1
            if sim_steps % ze.HOLD_STEPS == 0:
                jaw = ze._np(so101.get_link(ze.JAW_LINK).get_pos())
                cube_p = ze._np(cube.get_pos())
                grip_q = float(ze._np(so101.get_dofs_position())[5])
                monitor.update(jaw, cube_p, target_p, grip_q)
            return res

        scene.step = monitored_step
        try:
            oracle.run_episode(
                cube, target_zone, th, _setup.is_success, sub_goals,
                language_instruction=scene_p.language_instruction,
            )
        finally:
            scene.step = orig_step

        m = monitor.summary("oracle_end")
        rows.append({
            "episode": ep,
            "oracle_success_carry": m["success_carry"],
            "oracle_success_strict": m["success_strict"],
            "oracle_reached_raw": m["reached_raw"],
            "oracle_grasped_raw": m["grasped_raw"],
            "oracle_min_grasp_dist": m["min_grasp_dist"],
            "oracle_failure_mode": m["failure_mode"],
            "cube_speed_step0": round(float(cube_speed_step0), 5),
            "cube_x": float(cxy[0]), "cube_y": float(cxy[1]),
            "target_x": float(txy[0]), "target_y": float(txy[1]),
            **sphere_geometry(scene_p.spheres, cxy, txy),
        })
        print(
            f"{ep:4d} strict={m['success_strict']} reach={m['reached_raw']} "
            f"grasp={m['grasped_raw']} min_d={m['min_grasp_dist']:.4f} "
            f"v0={cube_speed_step0:.4f}",
            flush=True,
        )

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = {
        k: float(np.mean([r[k] for r in rows]))
        for k in ("oracle_success_carry", "oracle_success_strict",
                  "oracle_reached_raw", "oracle_grasped_raw")
    }
    s["oracle_min_grasp_dist_p95"] = float(np.percentile([r["oracle_min_grasp_dist"] for r in rows], 95))
    s["cube_speed_step0_max"] = float(max(r["cube_speed_step0"] for r in rows))
    if s["cube_speed_step0_max"] > 0.01:
        print(f"[warn] cube_speed_step0 max = {s['cube_speed_step0_max']:.3f} m/s: the "
              f"initial state is not at rest; lengthen the settle in reset_episode or "
              f"reset rigid-body velocities (shared with the eval protocol).")
    out.with_suffix(".json").write_text(json.dumps({
        "scene_perturbation": scene_p.label,
        "reach_radius": a.reach_radius,
        "n": a.n,
        **s,
    }, indent=2))
    print(f"[ok] {out}: oracle TSR carry={s['oracle_success_carry']:.1%} strict={s['oracle_success_strict']:.1%}")


if __name__ == "__main__":
    main()