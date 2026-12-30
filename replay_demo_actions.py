"""
Replay recorded demo actions through the EVALUATION control loop (10 Hz, hold).
If these actions fail here, a policy that copies them perfectly also fails.

    python icra/replay_demo_actions.py runs/paper-v3/data/pilot/lerobot
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import zeroshot_eval as ze
from episode_metrics import EpisodeMonitor, MetricConfig
from scene_params import NOMINAL_PERTURBATION, NOMINAL_SCENE

root = Path(sys.argv[1])
manifest = json.loads((root / "generation_manifest.json").read_text())
spawns = [s for s in manifest["episode_spawns"] if s["success"]]
assert spawns, "manifest has no episode_spawns: fix oracle_direct.py first"

df = pd.concat(pd.read_parquet(p) for p in sorted(root.glob("data/*/*.parquet")))
df = df.sort_values("index")
assert df["episode_index"].nunique() == len(spawns), "episode count mismatch"

xml = str((ze._script_dir / ".." / "so101_arm" / "so101_new_calib.xml").resolve())
(scene, so101, cube, target, _, _, _, _, th) = ze.build_scene(
    xml, NOMINAL_PERTURBATION, NOMINAL_SCENE)

results = []
for ep, s in enumerate(spawns):
    ze.reset_episode(scene, so101, cube, target, th, s["cube_xy"], s["target_xy"])
    monitor = EpisodeMonitor(th, MetricConfig(policy_dt=ze.POLICY_DT))
    target_p = ze._np(target.get_pos())
    actions = np.stack(df[df["episode_index"] == ep]["action"].to_numpy())
    actions = np.concatenate([actions, np.repeat(actions[-1:], 10, axis=0)])

    for a in actions:
        for _ in range(ze.HOLD_STEPS):
            so101.control_dofs_position(a[:5], dofs_idx_local=ze.ARM_DOFS)
            so101.control_dofs_position(a[5:6], dofs_idx_local=ze.GRIPPER_DOF)
            scene.step()
        monitor.update(ze._np(so101.get_link(ze.JAW_LINK).get_pos()),
                       ze._np(cube.get_pos()), target_p,
                       float(ze._np(so101.get_dofs_position())[5]))

    m = monitor.summary("replay")
    results.append(m["success_strict"])
    print(f"ep {ep:3d}  strict={m['success_strict']}  mode={m['failure_mode']}  "
          f"min_grasp_dist={m['min_grasp_dist']:.4f}  frames={len(actions) - 10}")

print(f"\nReplay strict success: {np.mean(results):.1%} ({sum(results)}/{len(results)})")