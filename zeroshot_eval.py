"""
zeroshot_eval.py
----------------
Run N rollouts of a SmolVLA checkpoint in the Genesis scene under one
perturbation condition and one execution horizon, and record per-episode
outcomes, sub-goal diagnostics, trajectories and (optionally) videos.

-------------------------------------------------------------------------
SPEED
  * The policy only looks at the observation when it re-plans (every
    --n_action_steps steps). Cameras are now rendered ONLY on those steps
    (k=50: ~2 renders per episode instead of 60; k=10: 6 instead of 60).
    The action chunk is managed here via policy.predict_action_chunk(), which
    is exactly what select_action() does internally. `--backend select_action`
    keeps the old every-step path as a reference for an equivalence check.
  * Blanked cameras are not rendered at all (the policy gets the same blank).
  * Witness cameras are only CREATED when some episode is recorded, and only
    rendered for recorded episodes. Frames are streamed to disk, not kept in RAM.
  * Episodes end early once strict success has held for 3 steps, or the cube
    has fallen off the table.

VIDEOS
  * --video_episodes "0-4" records those episode indices in EVERY condition
    (same matched initial states), so videos line up across conditions/horizons
    for side-by-side figures (make_comparison_video.py).
  * --episodes "37,52" re-runs only those episodes (seeded identically) to
    render failures after a fast video-free sweep; --reference_csv checks
    the replay reproduces the original outcomes.

METRICS
  * success_strict (released, at rest, on target) and success_carry (the old
    criterion) are both recorded; --success_metric picks which fills the
    `success` column (default strict). Raw sub-goal latches, a failure
    taxonomy, time-to-event and continuous distances are logged; legacy
    columns (reached/lifted/placed/pss) keep their exact old semantics.
  * trajectories.npz: per-step joint state, action, jaw/cube position, flags.
  * --probe_nominal: at every re-plan, also run the policy on the UNPERTURBED
    camera views (same state, same noise) and log how far the actions diverge.

PROVENANCE
  * run_summary.json records code hashes, git commit, package versions, GPU,
    checkpoint fingerprint, matched-set hash, all thresholds and CLI args.
    analyze_paper.py refuses to compare runs whose provenance differs.

Usage
-----
    python zeroshot_eval.py --run_root paper-v2 --checkpoint $CKPT \\
        --matched_eval_set $MATCH --n 100 --n_action_steps 10 \\
        --tilt_target wrist --tilt_deg 10 --video_episodes 0-4
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import shutil

import numpy as np
import torch

from scene_params import (
    IMG_RES, DEFAULT_CUBE_COLOR, CUBE_COLORS, language_instruction_for,
    CameraPerturbation, NOMINAL_PERTURBATION,
    ScenePerturbation, NOMINAL_SCENE,
    CUBE_POSITIONS, SPHERE_PRESETS, BLACKOUT_MODES, BLANK_FILLS, CAMERA_SLOT_SWAPS,
)
from episode_metrics import (
    EpisodeMonitor, MetricConfig, FAILURE_MODES, parse_index_spec, sphere_geometry,
)
from video_utils import (
    VideoRecorder, policy_strip, presentation_grid, annotate_grid, append_manifest,
)

import genesis as gs

try:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
except ImportError:
    print("[error] lerobot not installed or SmolVLA policy not found.")
    sys.exit(1)

import importlib.util


def _import_from(module_name, file_path):
    """Import a module from an explicit file path (used for sibling scripts)."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_script_dir = Path(__file__).resolve().parent
_setup = _import_from("two_camera_setup", _script_dir / "two_camera_setup.py")
build_environment = _setup.build_environment
attach_cameras = _setup.attach_cameras
attach_witness_cameras_with_robot = _setup.attach_witness_cameras_with_robot

PROTOCOL_VERSION = "2.0"
# Files whose content can change an episode's OUTCOME. Their hash is stored
# in run_summary.json; analyze_paper.py only compares runs with equal hashes.
OUTCOME_SOURCE_FILES = ("zeroshot_eval.py", "episode_metrics.py",
                        "scene_params.py", "two_camera_setup.py")

#                                                                               
#  Rollout constants
#                                                                               
SIM_DT       = _setup.SIM_DT
HOLD_STEPS   = 10    # simulator steps per policy step -> 10 Hz, = dataset FPS
POLICY_DT    = SIM_DT * HOLD_STEPS
ARM_DOFS     = _setup.ARM_DOFS
GRIPPER_DOF  = _setup.GRIPPER_DOF
JAW_LINK     = _setup.JAW_LINK
ROLES        = (("context", "camera1"), ("wrist", "camera2"), ("top", "camera3"))
build_scene  = _setup.build_scene


#                                                                               
#  Policy wrapper
#                                                                               

class SmolVLAAgent:
    """
    SmolVLA + the checkpoint's own pre/post-processor pipeline.

    backend="chunk" (default): this class owns the action queue. When it is
    empty, it builds the observation, calls policy.predict_action_chunk()
    with explicitly sampled flow-matching noise, post-processes the first
    n_action_steps actions and queues them. This is the same computation as
    policy.select_action() (which also only uses the observation when its
    queue is empty), but it lets the caller skip rendering on steps where
    the observation would be ignored, and it makes re-plan steps explicit.

    The noise is drawn with policy.model.sample_noise() using the same shape
    sample_actions() would use, so the RNG stream is consumed identically to
    the select_action path. Each forward pass gets a CLONE of the noise:
    LeRobot's Euler integrator updates x_t (= the noise tensor) in place.

    backend="select_action": the previous behaviour (observation built and
    pre-processed every step). Kept as a reference: a pilot run with both
    backends must give identical CSVs (see the protocol).
    """

    def __init__(self, checkpoint: str, device: str, language_instruction: str,
                 n_action_steps: int, backend: str = "chunk"):
        self.instruction = language_instruction
        self.backend = backend
        print(f"[info] Loading SmolVLA checkpoint: {checkpoint}")
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint, device=device)
        cfg = self.policy.config
        if not 1 <= n_action_steps <= cfg.chunk_size:
            raise ValueError(f"n_action_steps ({n_action_steps}) must be in [1, {cfg.chunk_size}]")
        cfg.n_action_steps = n_action_steps
        self.k = n_action_steps
        self.chunk_size = cfg.chunk_size
        self.policy.eval()
        self.device = next(self.policy.parameters()).device
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=checkpoint,
        )
        if backend == "chunk" and not hasattr(self.policy, "predict_action_chunk"):
            raise RuntimeError("This lerobot version has no predict_action_chunk(); "
                               "use --backend select_action.")
        print(f"[info] chunk_size={cfg.chunk_size}  n_action_steps={cfg.n_action_steps}  "
              f"backend={backend}  empty_cameras={getattr(cfg, 'empty_cameras', 'n/a')}")
        self._queue: list[np.ndarray] = []
        self._step = 0

    def reset(self):
        self.policy.reset()
        self._queue = []
        self._step = 0

    def will_replan(self) -> bool:
        """True if the NEXT act() call consults the observation."""
        if self.backend == "chunk":
            return len(self._queue) == 0
        return self._step % self.k == 0

    def needs_observation(self) -> bool:
        return self.backend == "select_action" or len(self._queue) == 0

    def _raw_obs(self, images: dict, joint_state: np.ndarray) -> dict:
        obs = {}
        for key, arr in images.items():
            if arr is None:                      # absent camera: key omitted
                continue
            t = torch.from_numpy(np.ascontiguousarray(arr)).float() / 255.0
            obs[f"observation.images.{key}"] = t.permute(2, 0, 1)
        obs["observation.state"] = torch.from_numpy(joint_state.copy()).float()
        obs["task"] = self.instruction
        return obs

    def _sample_noise(self) -> torch.Tensor:
        cfg = self.policy.config
        return self.policy.model.sample_noise((1, cfg.chunk_size, cfg.max_action_dim), self.device)

    @torch.no_grad()
    def _chunk(self, images: dict, joint_state: np.ndarray, noise: torch.Tensor) -> np.ndarray:
        batch = self.preprocessor(self._raw_obs(images, joint_state))
        chunk = self.policy.predict_action_chunk(batch, noise=noise.clone())
        acts = [self.postprocessor(chunk[:, t, :]).squeeze(0).float().cpu().numpy()
                for t in range(self.k)]
        return np.stack(acts).astype(np.float32)

    @torch.no_grad()
    def act(self, images: dict, joint_state: np.ndarray, probe_images: dict | None = None):
        """Return (action (6,), info). info["replanned"] marks a new chunk."""
        info = {"replanned": False, "infer_ms": None, "probe_div": None, "probe_grip_div": None}

        if self.backend == "select_action":
            replan = self._step % self.k == 0
            t0 = time.perf_counter()
            batch = self.preprocessor(self._raw_obs(images, joint_state))
            a = self.policy.select_action(batch)
            if a.ndim == 3:
                a = a[:, 0, :]
            a = self.postprocessor(a).squeeze(0).float().cpu().numpy()
            if replan:
                info.update(replanned=True, infer_ms=1e3 * (time.perf_counter() - t0))
            self._step += 1
            return a.astype(np.float32), info

        if not self._queue:
            noise = self._sample_noise()
            t0 = time.perf_counter()
            acts = self._chunk(images, joint_state, noise)
            info.update(replanned=True, infer_ms=1e3 * (time.perf_counter() - t0))
            if probe_images is not None:
                # Counterfactual: same state, same noise, unperturbed cameras.
                ref = self._chunk(probe_images, joint_state, noise)
                info["probe_div"] = float(np.linalg.norm(acts[:, :5] - ref[:, :5], axis=1).mean())
                info["probe_grip_div"] = float(np.abs(acts[:, 5] - ref[:, 5]).mean())
            self._queue = list(acts)
        a = self._queue.pop(0)
        self._step += 1
        return a, info


#                                                                               
#  Scene
#                                                                               

def resolve_spawns(n: int, scene_perturbation: ScenePerturbation,
                   matched_pairs: list | None, seed: int):
    """
    Initial (cube_xy, target_xy) for episode indices 0..n-1. Computed up
    front so that running a SUBSET of episodes (--episodes) reproduces the
    same initial states. When both matched_pairs and a cube_position_preset
    are given, shifts the preset center by each episode's matched offset
    from nominal so target variance and episode pairing are preserved.
    """
    rng = np.random.default_rng(seed)
    nom_cube = np.array(CUBE_POSITIONS["nominal"]["cube_xy"], dtype=float)
    nom_target = np.array(CUBE_POSITIONS["nominal"]["target_xy"], dtype=float)
    spawns = []
    for ep in range(n):
        if matched_pairs is not None:
            p = matched_pairs[ep]
            m_cube = np.array(p["cube_xy"], dtype=float)
            m_target = np.array(p["target_xy"], dtype=float)
            if scene_perturbation.cube_position_preset is None:
                spawns.append((m_cube, m_target))
            else:
                base_cube, base_target = scene_perturbation.resolve_spawn(rng)
                spawns.append((
                    base_cube + (m_cube - nom_cube),
                    base_target + (m_target - nom_target),
                ))
        else:
            spawns.append(scene_perturbation.resolve_spawn(rng))
    return spawns


def reset_episode(scene, so101, cube, target_zone, table_height, cube_xy, target_xy,
                  scene_perturbation: ScenePerturbation = NOMINAL_SCENE,
                  sphere_entities: list | None = None):
    """Reset robot, cube, target zone and spheres, then settle for 20 steps."""
    # Full scene reset to clear solver state (velocities, contacts, warm-start)
    scene.reset()

    home = np.zeros(so101.n_dofs)
    so101.set_dofs_position(home)
    so101.set_dofs_velocity(np.zeros(so101.n_dofs))
    so101.control_dofs_position(home)

    cube.set_pos(np.array([cube_xy[0], cube_xy[1], table_height + 0.015]))
    cube.set_quat(np.array([1.0, 0.0, 0.0, 0.0]))
    target_zone.set_pos(np.array([target_xy[0], target_xy[1], table_height + 0.001]))

    if sphere_entities and scene_perturbation.spheres:
        for entity, cfg_s in zip(sphere_entities, scene_perturbation.spheres):
            entity.set_pos(np.array([cfg_s.xy[0], cfg_s.xy[1], table_height + cfg_s.radius]))
            entity.set_quat(np.array([1.0, 0.0, 0.0, 0.0]))

    for _ in range(20):
        so101.set_dofs_velocity(np.zeros(so101.n_dofs))
        so101.control_dofs_position(home)
        scene.step()


#                                                                               
#  Rollout
#                                                                               

def _render(cam, is_wrist: bool) -> np.ndarray:
    if is_wrist:
        cam.move_to_attach()        # update attached camera pose from gripper FK
    rgb, _, _, _ = cam.render()
    return np.asarray(rgb)


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def observe(training_cams: dict, perturbation: CameraPerturbation, blank_rng):
    """What the policy receives: {cam_key: image | None(absent)} and a per-role status."""
    images, status = {}, {}
    for role, key in ROLES:
        if perturbation.camera_is_absent(key):
            images[key], status[role] = None, "absent"
        elif perturbation.camera_is_zeroed(key):
            images[key] = perturbation.blank_for((IMG_RES[0], IMG_RES[1], 3), blank_rng)
            status[role] = "blank"
        else:
            images[key], status[role] = _render(training_cams[role], role == "wrist"), "ok"
    if perturbation.camera_slots != "none":
        # Keys/roles below are INPUT SLOTS: slot `key` receives the (already
        # perturbed) image of physical camera slot_source(key).
        role_of = dict((k, r) for r, k in ROLES)
        images = {key: images[perturbation.slot_source(key)] for _, key in ROLES}
        status = {role: status[role_of[perturbation.slot_source(key)]] for role, key in ROLES}
    return images, status


class TrajLog:
    """Per-step arrays for every episode of the run -> trajectories.npz."""
    FIELDS = ("episode", "t", "replan", "qpos", "action", "jaw", "cube", "gripper_q",
              "d_grasp", "reached", "grasped", "carry", "strict", "probe_div")
    FLOAT_FIELDS = ("qpos", "action", "jaw", "cube", "gripper_q", "d_grasp", "probe_div")

    def __init__(self):
        self.rows = {f: [] for f in self.FIELDS}
        self.targets = {}

    def clear(self):
        self.rows = {f: [] for f in self.FIELDS}
        self.targets = {}

    def add(self, **kw):
        for f in self.FIELDS:
            self.rows[f].append(kw[f])

    def save(self, path: Path):
        arr = {
            f: np.asarray(v, dtype=np.float32 if f in self.FLOAT_FIELDS else None)
            for f, v in self.rows.items()
        }
        eps = sorted(self.targets)
        arr["target_episode"] = np.asarray(eps, dtype=np.int32)
        arr["target_xyz"] = np.asarray([self.targets[e] for e in eps], dtype=np.float32)
        # Keep the .npz suffix so numpy does not append a second one.
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **arr)
        tmp.replace(path)

    @classmethod
    def merge_parts(cls, parts_dir: Path, episodes: list[int], out_path: Path):
        merged = {f: [] for f in cls.FIELDS}
        target_eps, target_xyz = [], []
        for ep in episodes:
            with np.load(parts_dir / f"ep{ep:04d}.npz") as d:
                for f in cls.FIELDS:
                    merged[f].append(d[f])
                target_eps.append(d["target_episode"])
                target_xyz.append(d["target_xyz"])
        arr = {
            f: (np.concatenate(merged[f], axis=0) if merged[f]
                else np.asarray([], dtype=np.float32 if f in cls.FLOAT_FIELDS else None))
            for f in cls.FIELDS
        }
        arr["target_episode"] = (np.concatenate(target_eps, axis=0) if target_eps
                                 else np.asarray([], dtype=np.int32))
        arr["target_xyz"] = (np.concatenate(target_xyz, axis=0) if target_xyz
                             else np.asarray([], dtype=np.float32).reshape(0, 3))
        tmp = out_path.with_name(out_path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **arr)
        tmp.replace(out_path)


def run_rollout(agent: SmolVLAAgent, scene, so101, cube, target_zone, training_cams: dict,
                table_height: float, perturbation: CameraPerturbation, *,
                ep: int, max_steps: int, metric_cfg: MetricConfig,
                traj: TrajLog | None = None, recorder: VideoRecorder | None = None,
                witness_cams: dict | None = None, witness_every: int = 4,
                probe_cams: dict | None = None, title: str = "") -> dict:
    agent.reset()
    monitor = EpisodeMonitor(table_height, metric_cfg)
    target_p = _np(target_zone.get_pos())
    if traj is not None:
        traj.targets[ep] = target_p
    recording = recorder is not None and witness_cams is not None
    witness_fps = 1.0 / (SIM_DT * witness_every)
    chips = {"REACH": False, "GRASP": False, "OVER TARGET": False, "SUCCESS": False}

    reason, steps, sim_step = "timeout", max_steps, 0
    n_replans, infer_ms, probe_divs, probe_grip = 0, [], [], []
    pixel_mad = None
    vis_rng = np.random.default_rng(10_000 + ep)   # blanks drawn only for video frames
    last_policy_view, last_grid = None, None

    for step in range(max_steps):
        #      Observation (rendered only when the policy will use it, or when recording)
        images = {}
        status = {}
        policy_looks = agent.needs_observation()
        step_blank_rng = np.random.default_rng(1_000_000 * ep + step)
        if policy_looks or recording:
            images, status = observe(training_cams, perturbation,
                                     step_blank_rng if policy_looks else vis_rng)
        probe_images = None
        if probe_cams is not None and agent.will_replan():
            probe_images = {key: _render(probe_cams[role], role == "wrist") for role, key in ROLES}
            if step == 0 and images:
                pixel_mad = {
                    role: round(float(np.abs(images[key].astype(np.float32) -
                                             probe_images[key].astype(np.float32)).mean()), 3)
                    for role, key in ROLES if images.get(key) is not None
                }

        qpos = _np(so101.get_dofs_position())
        action, info = agent.act(images, qpos[:6], probe_images)
        if info["replanned"]:
            n_replans += 1
            if info["infer_ms"] is not None:
                infer_ms.append(info["infer_ms"])
            if info["probe_div"] is not None:
                probe_divs.append(info["probe_div"])
                probe_grip.append(info["probe_grip_div"])

        if recording:
            last_policy_view = policy_strip({role: images[key] for role, key in ROLES}, status)
            recorder.add("policy/combined", last_policy_view, fps=1.0 / POLICY_DT)

        #      Execute the action for HOLD_STEPS simulator steps
        arm_target, gripper_target = action[:5], np.array([action[5]])
        for _ in range(HOLD_STEPS):
            so101.control_dofs_position(arm_target, dofs_idx_local=ARM_DOFS)
            so101.control_dofs_position(gripper_target, dofs_idx_local=GRIPPER_DOF)
            scene.step()
            sim_step += 1
            if recording and sim_step % witness_every == 0:
                wf = {r: _render(witness_cams[f"witness_{r}"], r == "wrist")
                      for r in ("context", "top", "wrist")}
                for r, f in wf.items():
                    recorder.add(f"witness/{r}", f, fps=witness_fps)
                last_grid = presentation_grid(wf["context"], wf["top"], wf["wrist"],
                                              last_policy_view, info["replanned"])
                recorder.add("presentation",
                             annotate_grid(last_grid, title,
                                           f"ep {ep}   t = {sim_step * SIM_DT:4.1f} s",
                                           chips, replan=info["replanned"]),
                             fps=witness_fps)

        #      Sub-goals / termination
        jaw = _np(so101.get_link(JAW_LINK).get_pos())
        cube_p = _np(cube.get_pos())
        grip_q = float(_np(so101.get_dofs_position())[5])
        m = monitor.update(jaw, cube_p, target_p, grip_q)
        chips = {"REACH": monitor.lat["reached"], "GRASP": monitor.lat["grasped"],
                 "OVER TARGET": monitor.lat["carry"], "SUCCESS": m["strict"]}
        if traj is not None:
            traj.add(episode=ep, t=step, replan=info["replanned"], qpos=qpos[:6], action=action,
                     jaw=jaw, cube=cube_p, gripper_q=grip_q, d_grasp=m["d_grasp"],
                     reached=m["reached"], grasped=m["grasped"], carry=m["carry"],
                     strict=m["strict"],
                     probe_div=np.nan if info["probe_div"] is None else info["probe_div"])
        stop = monitor.should_stop()
        if stop is not None:
            reason, steps = stop, step + 1
            break

    result = monitor.summary(reason)
    result.update({
        "steps": steps,
        "n_replans": n_replans,
        "infer_ms_mean": round(float(np.mean(infer_ms)), 2) if infer_ms else None,
        "probe_div_mean":  round(float(np.mean(probe_divs)), 5) if probe_divs else None,
        "probe_div_k3":    round(float(np.mean(probe_divs[:3])), 5) if probe_divs else None,
        "pixel_mad_step0": json.dumps(pixel_mad) if pixel_mad is not None else None,
        "probe_div_first": round(float(probe_divs[0]), 5) if probe_divs else None,
        "probe_grip_div_mean": round(float(np.mean(probe_grip)), 5) if probe_grip else None,
    })

    if recording and last_grid is not None:     # 1.5 s end card with the outcome
        outcome = "success" if result["success_strict"] else f"fail: {result['failure_mode']}"
        end = annotate_grid(last_grid, title, f"ep {ep}   end ({reason})", chips,
                            replan=False, outcome=outcome)
        for _ in range(int(1.5 * witness_fps)):
            recorder.add("presentation", end, fps=witness_fps)
    return result


#                                                                               
#  Provenance and summary
#                                                                               

def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _pkg_version(name: str):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def collect_provenance(args) -> dict:
    files = {f: _sha256_file(_script_dir / f)[:16]
             for f in OUTCOME_SOURCE_FILES if (_script_dir / f).exists()}
    if getattr(args, "xml", None):
        xml_path = Path(args.xml)
        if xml_path.exists():
            files[f"xml:{xml_path.name}"] = _sha256_file(xml_path)[:16]
            for stl in sorted(xml_path.parent.rglob("*.stl")):
                files[f"stl:{stl.name}"] = _sha256_file(stl)[:16]
    code_hash = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16]

    def _git(*cmd, cwd=_script_dir):
        try:
            return subprocess.run(["git", *cmd], cwd=cwd, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:
            return None

    import importlib.util
    try:
        spec = importlib.util.find_spec("lerobot")
        lerobot_dir = Path(spec.origin).resolve().parent if spec and spec.origin else None
    except (ImportError, ValueError):
        lerobot_dir = None   # stubbed/unusually imported lerobot: provenance degrades to None

    ckpt = {"path": args.checkpoint}
    p = Path(args.checkpoint)
    if p.is_dir():
        # Hash ALL files in the checkpoint folder. LeRobot uses varying
        # filenames for preprocessor/normalizer/processor files across
        # versions (e.g. policy_preprocessor.json,
        # *_normalizer_processor.safetensors). Hashing everything ensures
        # no file that affects policy outputs is missed.
        for fp in sorted(p.iterdir()):
            if fp.is_file():
                ckpt[f"sha256_{fp.name}"] = _sha256_file(fp)[:16]
    else:
        ckpt["note"] = "hub id or missing local path; pin a revision for reproducibility"

    return {
        "protocol_version": PROTOCOL_VERSION,
        "outcome_code_hash": code_hash,
        "outcome_source_sha256": files,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "lerobot_source": {
            "path": str(lerobot_dir) if lerobot_dir else None,
            "git_commit": _git("rev-parse", "HEAD", cwd=lerobot_dir) if lerobot_dir else None,
            "git_dirty": bool(_git("status", "--porcelain", cwd=lerobot_dir)) if lerobot_dir else None,
        },
        "checkpoint_fingerprint": ckpt,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "lerobot": _pkg_version("lerobot"), "genesis": _pkg_version("genesis-world"),
                     "numpy": np.__version__},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "hostname": socket.gethostname(),
        "argv": sys.argv,
    }


def build_run_summary(records, args, perturbation, scene_perturbation, csv_path,
                      provenance, metric_cfg, matched_info, spawn_source, timing,
                      video_eps, replay_check, chunk_size):
    n = len(records)
    count = lambda k: int(sum(1 for r in records if r[k]))
    modes = {m: int(sum(1 for r in records if r["failure_mode"] == m)) for m in FAILURE_MODES}
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        **provenance,
        "checkpoint": args.checkpoint,
        "checkpoint_id": args.checkpoint_id or Path(args.checkpoint).name,
        "train_seed": args.train_seed,
        "env_seed": args.seed,
        "n_action_steps": args.n_action_steps,
        "chunk_size": chunk_size,
        # "chunk_open_loop" = full 50-step chunk executed before re-planning
        # (up to 2 observations when max_steps=60).
        "loop_mode": "chunk_open_loop" if args.n_action_steps >= chunk_size else "closed_loop",
        "backend": args.backend,
        "max_steps": args.max_steps,
        "success_metric": args.success_metric,
        "metric_config": metric_cfg.to_dict(),
        "matched_eval_set": matched_info,
        "spawn_source": spawn_source,
        "dataset_dir": args.dataset_dir,
        "csv_path": str(csv_path),
        "camera_perturbation": perturbation.label,
        "camera_perturbation_params": perturbation.as_dict(),
        "scene_perturbation": scene_perturbation.label,
        "scene_perturbation_params": scene_perturbation.as_dict(),
        "language_instruction": scene_perturbation.language_instruction,
        "episodes_run": [r["episode"] for r in records],
        "total_episodes": n,
        "successes": count("success"),
        "tsr": count("success") / n,
        "tsr_strict": count("success_strict") / n,
        "tsr_ever_strict": count("ever_strict") / n,
        "tsr_carry": count("success_carry") / n,
        "p_reached_raw": count("reached_raw") / n,
        "p_grasped_raw": count("grasped_raw") / n,
        "pushed_successes": count("pushed_success"),
        "failure_modes": modes,
        "consistency_violations": {
            "grasp_without_reach": count("violation_grasp_without_reach"),
            "success_without_grasp": count("violation_success_without_grasp"),
        },
        # legacy aggregates (old semantics)
        "reached_count": count("reached"),
        "lifted_count": count("lifted"),
        "grasped_count": count("lifted"),
        "placed_count": count("placed"),
        "mean_pss": round(float(np.mean([r["pss"] for r in records])), 6),
        "timing": timing,
        "pixel_mad_step0": next(
            (json.loads(r["pixel_mad_step0"]) for r in records if r.get("pixel_mad_step0")),
            None,
        ),
        "video_episodes": sorted(video_eps),
        "replay_check": replay_check,
    }


def write_run_summary(summary, out_dir: Path) -> Path:
    path = out_dir / "run_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"[ok] Run summary saved → {path}")
    return path


def _replay_check(records, reference_csv: str, max_mismatch_frac: float = 0.02) -> dict:
    ref = {}
    with open(reference_csv) as f:
        for row in csv.DictReader(f):
            ref[int(row["episode"])] = row
    exact_keys = ("success_strict", "success_carry", "failure_mode", "ever_strict")
    abs_tol = {"steps": 2, "n_replans": 1}           # sim drift allowance
    rel_keys = ("probe_div_mean", "probe_div_first")  # trajectory divergence, rel tol 25%
    diverged, mismatches = [], []
    for r in records:
        rr = ref.get(r["episode"])
        if rr is None:
            diverged.append(r["episode"])
            mismatches.append({"episode": r["episode"], "reason": "not in reference"})
            continue
        bad = []
        for key in exact_keys:                        # absent in old reference CSVs -> skipped
            if key in rr and str(r[key]) != rr[key]:
                bad.append({"field": key, "replay": r[key], "reference": rr[key]})
        for key, tol in abs_tol.items():
            if key in rr and rr[key] not in ("", None) and r.get(key) is not None:
                if abs(float(r[key]) - float(rr[key])) > tol:
                    bad.append({"field": key, "replay": r[key], "reference": rr[key]})
        for key in rel_keys:
            if key in rr and rr[key] not in ("", None) and r.get(key) is not None:
                a, b = float(r[key]), float(rr[key])
                if abs(a - b) > max(1e-3, 0.25 * max(abs(a), abs(b))):
                    bad.append({"field": key, "replay": r[key], "reference": rr[key]})
        if bad:
            diverged.append(r["episode"])
            mismatches.append({"episode": r["episode"], "fields": bad})
    allowed = max(1, int(len(records) * max_mismatch_frac))
    if len(diverged) > allowed:
        print(f"[warn] Replay diverges from {reference_csv} in {len(diverged)}/{len(records)} "
              f"episode(s) (tolerance {allowed}). Simulation is not bit-reproducible across "
              f"processes; treat replays as illustrative. First: {mismatches[:3]}")
    else:
        print(f"[ok] Replay within tolerance: {len(diverged)}/{len(records)} episode(s) "
              f"diverged (allowed {allowed}).")
    return {"reference_csv": reference_csv, "n_episodes": len(records),
            "n_diverged": len(diverged), "allowed_diverged": allowed,
            "max_mismatch_frac": max_mismatch_frac, "mismatches": mismatches[:50]}


#                                                                               
#  Main
#                                                                               

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xml", default=None,
                   help="SO-101 MJCF. Default: <script dir>/../so101_arm/so101_new_calib.xml")
    p.add_argument("--checkpoint", required=True,
                   help="Path to fine-tuned checkpoint. Required - do not evaluate smolvla_base by accident.")
    p.add_argument("--checkpoint_id", default=None,
                   help="Label for this checkpoint (e.g. seed0). Required once you have >1.")
    p.add_argument("--train_seed", type=int, default=None)
    p.add_argument("--n", type=int, default=100,
                   help="Episode index range 0..n-1 (and the matched-set prefix used).")
    p.add_argument("--episodes", default=None,
                   help="Run only these indices within 0..n-1, e.g. '3,17,40-42' (replay). "
                        "Initial states and noise seeds are identical to the full run.")
    p.add_argument("--reference_csv", default=None,
                   help="With --episodes: check the replayed outcomes against this CSV.")
    p.add_argument("--out", default=None, help="Explicit output CSV path (wins over --run_root).")
    p.add_argument("--run_root", default=None,
                   help="Campaign tag; output goes to runs/<tag>/eval/k<K>/<slug>/.")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="Resume an incomplete run from saved per-episode files instead "
                        "of failing or deleting partial results.")
    p.add_argument("--seed", type=int, default=42,
                   help="Env seed: spawn sampling (if no matched set) and per-episode "
                        "flow-matching noise seed = seed*100000 + episode.")
    p.add_argument("--dataset_dir", default="demos/lerobot/",
                   help="Dataset dir for the seed-collision guard: its generation_manifest.json "
                        "seed is compared with the matched eval set seed. The default does not "
                        "exist under run_sweep.sh, so pass the real dir in $COMMON; otherwise "
                        "the guard only checks the checkpoint's finetune_run.json.")
    p.add_argument("--matched_eval_set", default=None)
    p.add_argument("--n_action_steps", type=int, required=True,
                   help="Actions executed per inference. REQUIRED (no silent default): "
                        "50 = open loop for chunk_size 50, 10 = closed loop at 1 Hz re-planning.")
    p.add_argument("--max_steps", type=int, default=90,
                   help="Policy steps per episode (10 Hz). Demos are ~48 steps; 90 allows closed-loop recovery. Pilot with videos to freeze this value.")
    p.add_argument("--backend", default="chunk", choices=["chunk", "select_action"])
    p.add_argument("--success_metric", default="strict", choices=["strict", "carry"],
                   help="Which criterion fills the `success` column (both are always logged).")
    p.add_argument("--reach_radius", type=float, default=MetricConfig.reach_radius,
                   help="m from jaw origin to the oracle grasp point. Calibrate on oracle "
                        "rollouts BEFORE the campaign, then freeze.")
    # videos
    p.add_argument("--video_episodes", default="none",
                   help="Episode indices to record: 'none', 'all', '0-4', '0,7,12'.")
    p.add_argument("--no_videos", action="store_true", help="Alias for --video_episodes none.")
    p.add_argument("--witness_every", type=int, default=4,
                   help="Witness frame every N sim steps (4 -> 25 fps, real time).")
    p.add_argument("--video_crf", type=int, default=20)
    # diagnostics
    p.add_argument("--probe_nominal", action="store_true",
                   help="Also compute actions from unperturbed cameras at each re-plan "
                        "(same state + noise) and log the divergence. ~2x inference cost.")
    p.add_argument("--deterministic", action="store_true",
                   help="torch deterministic algorithms (slower, best-effort: warn_only=True at "
                        "line ~754 tolerates non-deterministic CUDA ops). Use for the "
                        "reproducibility check.")
    # camera perturbation
    p.add_argument("--blackout_mode", default="none", choices=sorted(BLACKOUT_MODES))
    p.add_argument("--blank_fill", default="black", choices=list(BLANK_FILLS))
    p.add_argument("--camera_slots", default="none", choices=list(CAMERA_SLOT_SWAPS),
                   help="Feed two cameras into each other's policy input slot (all views present).")
    p.add_argument("--pos_target", default=None, choices=[None, "context", "wrist", "top"])
    p.add_argument("--pos_offset", nargs=3, type=float, default=[0.0, 0.0, 0.0],
                   metavar=("DX", "DY", "DZ"),
                   help="Metres. World frame for context/top; GRIPPER-LINK frame for wrist.")
    p.add_argument("--tilt_target", default=None, choices=[None, "context", "wrist", "top"])
    p.add_argument("--tilt_deg", type=float, default=0.0)
    # scene perturbation
    p.add_argument("--cube_color", default=DEFAULT_CUBE_COLOR, choices=list(CUBE_COLORS.keys()))
    p.add_argument("--prompt_color", default=None, choices=[None] + list(CUBE_COLORS.keys()),
                   help="Use the canonical prompt for this color (decouples prompt from --cube_color).")
    p.add_argument("--instruction_override", default=None,
                   help="Exact language instruction string (overrides --cube_color / --prompt_color).")
    p.add_argument("--cube_pos", default=None, choices=[None] + list(CUBE_POSITIONS.keys()))
    p.add_argument("--spheres", default="none", choices=list(SPHERE_PRESETS.keys()))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.out is None and args.run_root is None:
        sys.exit("[error] Either --out or --run_root is required.")
    if args.no_videos:
        args.video_episodes = "none"
    if args.reference_csv and not args.episodes:
        sys.exit("[error] --reference_csv only makes sense with --episodes.")
    if args.probe_nominal and args.backend != "chunk":
        sys.exit("[error] --probe_nominal requires --backend chunk.")
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False

    perturbation = CameraPerturbation(
        blackout_mode=args.blackout_mode, position_target=args.pos_target,
        position_offset=tuple(args.pos_offset), tilt_target=args.tilt_target,
        tilt_deg=args.tilt_deg, blank_fill=args.blank_fill, camera_slots=args.camera_slots,
    )
    override = args.instruction_override
    if override is None and args.prompt_color is not None:
        override = language_instruction_for(args.prompt_color)

    scene_perturbation = ScenePerturbation(
        cube_color=args.cube_color, cube_position_preset=args.cube_pos,
        spheres=SPHERE_PRESETS[args.spheres],
        instruction_override=override,
    )

    metric_cfg = MetricConfig(reach_radius=args.reach_radius, policy_dt=POLICY_DT)

    selected = parse_index_spec(args.episodes or "all", args.n)
    if not selected:
        sys.exit("[error] Episode selection is empty; nothing to run. "
                 "Omit --episodes for all episodes, or pass at least one index.")
    video_eps = set(parse_index_spec(args.video_episodes, args.n)) & set(selected)
    replay = args.episodes is not None

    #      Output paths                                                                                                                 
    from run_naming import run_root as _run_root, condition_slug, eval_paths, refuse_if_exists
    slug = condition_slug(perturbation, scene_perturbation)
    if args.out is not None:
        out_csv = Path(args.out)
    else:
        paths = eval_paths(
            _run_root(args.run_root),
            slug,
            args.n_action_steps,
            checkpoint_id=args.checkpoint_id,
        )
        out_csv = (paths["dir"] / "replay" / "zeroshot.csv") if replay else paths["csv"]
        prefix = f"{args.checkpoint_id}/" if args.checkpoint_id else ""
        print(f"[run_root] {args.run_root} -> {prefix}k{args.n_action_steps}/{slug} -> {out_csv}")

    if args.resume and args.overwrite:
        sys.exit("[error] Pass either --resume or --overwrite, not both.")

    out_dir = out_csv.parent
    video_root = out_dir / "videos"
    summary_path = out_dir / "run_summary.json"
    partial_csv = out_csv.with_suffix(".partial.csv")
    partial_jsonl = out_csv.with_suffix(".partial.jsonl")
    partial_meta = out_dir / "partial_meta.json"
    traj_parts_dir = out_dir / ".traj_parts"
    
    if summary_path.is_file() and not args.overwrite:
        if args.resume:
            print(f"[ok] Run already complete ({summary_path}); skipping.")
            return
        refuse_if_exists(summary_path, "Run summary", args.overwrite)
    elif not args.overwrite and not args.resume:
        leftovers = [
            p for p in (out_csv, partial_csv, partial_jsonl, partial_meta,
                        traj_parts_dir, video_root / "manifest.json")
            if p.exists()
        ]
        if leftovers:
            sys.exit(
                f"[error] Incomplete prior run found in {out_dir} "
                f"({[p.name for p in leftovers]}), without run_summary.json. "
                f"Pass --resume to continue, or delete {out_dir} / pass --overwrite to rerun."
            )
    out_dir.mkdir(parents=True, exist_ok=True)

    #      Initial states                                                                                                             
    matched_pairs, matched_info = None, None
    if args.matched_eval_set:
        md = json.loads(Path(args.matched_eval_set).read_text())
        matched_pairs = md["cube_target_pairs"]
        computed_hash = hashlib.sha256(
            json.dumps(matched_pairs, sort_keys=True).encode()
        ).hexdigest()[:16]
        if md.get("content_hash") and computed_hash != md["content_hash"]:
            sys.exit(f"[error] {args.matched_eval_set} content_hash mismatch: "
                     f"expected {md['content_hash']}, got {computed_hash}.")

        # Guard against evaluating on the exact training spawn distribution
        match_seed = md.get("generation_seed")
        if match_seed is not None:
            ds_seeds = {}
            manifest_p = Path(args.dataset_dir) / "generation_manifest.json"
            if manifest_p.exists():
                ds_seeds[str(manifest_p)] = json.loads(manifest_p.read_text()).get("seed")
            ckpt_p = Path(args.checkpoint)
            if ckpt_p.exists():
                for parent in ckpt_p.resolve().parents:
                    ft_meta = parent / "finetune_run.json"
                    if ft_meta.exists():
                        ds_seeds[str(ft_meta)] = json.loads(ft_meta.read_text()).get("dataset_generation_seed")
                        break
            for src, ds_seed in ds_seeds.items():
                if ds_seed is not None and int(ds_seed) == int(match_seed):
                    sys.exit(f"[error] matched_eval_set generation_seed ({match_seed}) equals "
                             f"dataset_generation_seed in {src}; eval spawns would duplicate "
                             f"training spawns.")

        if args.n > len(matched_pairs):
            sys.exit(f"[error] --n {args.n} exceeds the matched set's {len(matched_pairs)} episodes.")
        matched_info = {"path": args.matched_eval_set, "content_hash": computed_hash}

    if matched_info and scene_perturbation.cube_position_preset:
        spawn_source = "matched_preset"
    elif scene_perturbation.cube_position_preset:
        spawn_source = "preset"
    elif matched_info:
        spawn_source = "matched"
    else:
        spawn_source = "random"

    
    if spawn_source == "random":
        print("[warn] No matched eval set: episodes are NOT paired with other conditions.")
    spawns = resolve_spawns(args.n, scene_perturbation, matched_pairs, args.seed)

    print(f"[camera perturbation] {perturbation.label}")
    print(f"[scene  perturbation] {scene_perturbation.label}")
    print(f"[episodes] {len(selected)} of 0..{args.n - 1}   videos: {sorted(video_eps) or 'none'}")

    xml_path = (str((_script_dir / ".." / "so101_arm" / "so101_new_calib.xml").resolve())
                if args.xml is None else os.path.abspath(args.xml))
    args.xml = xml_path   # resolved path, so collect_provenance can hash the robot model
    (scene, so101, cube, target_zone, sphere_entities, training_cams, witness_cams,
     probe_cams, table_height) = build_scene(
        xml_path, perturbation, scene_perturbation,
        with_witness=bool(video_eps), with_probe=args.probe_nominal)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = SmolVLAAgent(args.checkpoint, device, scene_perturbation.language_instruction,
                         args.n_action_steps, backend=args.backend)

    provenance = collect_provenance(args)
    title = f"k={args.n_action_steps} | {slug} | witness view: nominal camera pose"
    run_info = {"condition": slug, "n_action_steps": args.n_action_steps,
                "camera_perturbation": perturbation.label,
                "scene_perturbation": scene_perturbation.label,
                "checkpoint_id": args.checkpoint_id or Path(args.checkpoint).name}


    resume_sig = {
        "outcome_code_hash": provenance["outcome_code_hash"],
        "checkpoint_fingerprint": provenance["checkpoint_fingerprint"],
        "matched_eval_set": matched_info,
        "spawn_source": spawn_source,
        "env_seed": args.seed,
        "n_action_steps": args.n_action_steps,
        "max_steps": args.max_steps,
        "backend": args.backend,
        "probe_nominal": args.probe_nominal,
        "success_metric": args.success_metric,
        "metric_config": metric_cfg.to_dict(),
        "camera_perturbation": perturbation.label,
        "camera_perturbation_params": perturbation.as_dict(),
        "scene_perturbation": scene_perturbation.label,
        "scene_perturbation_params": scene_perturbation.as_dict(),
        "gpu": provenance["gpu"],
        "selected": selected,
        # lock video settings on resume.
        "video_eps": sorted(int(e) for e in video_eps),
        "video_crf": args.video_crf,
        "witness_every": args.witness_every,
    }

    records_by_ep: dict[int, dict] = {}
    if args.resume and (partial_jsonl.exists() or partial_meta.exists()):
        if not partial_meta.exists():
            sys.exit(f"[error] Cannot resume in {out_dir}: missing {partial_meta.name}.")
        saved_sig = json.loads(partial_meta.read_text())
        if json.dumps(saved_sig, sort_keys=True) != json.dumps(resume_sig, sort_keys=True):
            sys.exit(f"[error] Cannot resume in {out_dir}: settings or provenance changed. "
                     f"Pass --overwrite to start over.")
        if partial_jsonl.exists():
            lines = partial_jsonl.read_text().splitlines()
            for idx, line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    if idx == len(lines) - 1:
                        print(f"[warn] Ignoring incomplete trailing line in {partial_jsonl.name}")
                        break
                    raise
                ep_id = int(rec["episode"])
                if (traj_parts_dir / f"ep{ep_id:04d}.npz").is_file():
                    records_by_ep[ep_id] = rec
                else:
                    print(f"[warn] Missing trajectory part for ep {ep_id}; will re-run it.")
        # Issue D: remove orphaned .part.mp4 files left by a SIGKILL.
        if video_root.exists():
            for part in video_root.rglob("*.part.mp4"):
                part.unlink(missing_ok=True)
        print(f"[resume] Loaded {len(records_by_ep)} completed episode(s) from {out_dir}")
    else:
        partial_csv.unlink(missing_ok=True)
        partial_jsonl.unlink(missing_ok=True)
        partial_meta.unlink(missing_ok=True)
        if traj_parts_dir.exists():
            shutil.rmtree(traj_parts_dir)
        # delete old videos, posters, .part.mp4 files, and manifest.json.
        if video_root.exists():
            shutil.rmtree(video_root)

    traj_parts_dir.mkdir(parents=True, exist_ok=True)
    if not partial_meta.exists():
        partial_meta.write_text(json.dumps(resume_sig, indent=2, sort_keys=True))

    # Rewrite checkpoint files from validated rows so a torn line cannot cause duplicates.
    if records_by_ep:
        ordered = [records_by_ep[e] for e in selected if e in records_by_ep]
        with open(partial_jsonl, "w") as fj:
            for rec in ordered:
                fj.write(json.dumps(rec, default=lambda o: o.item()) + "\n")
            fj.flush()
            os.fsync(fj.fileno())
        with open(partial_csv, "w", newline="") as fc:
            w = csv.DictWriter(fc, fieldnames=list(ordered[0].keys()))
            w.writeheader()
            w.writerows(ordered)
            fc.flush()
            os.fsync(fc.fileno())

    traj = TrajLog()
    t_run = time.perf_counter()

    print(f"\n{'ep':>4}  {'result':>7}  {'mode':<26} {'steps':>5}  {'replans':>7}")
    print("─" * 60)
    for ep in selected:
        if ep in records_by_ep:
            continue
        ep_seed = args.seed * 100_000 + ep
        torch.manual_seed(ep_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(ep_seed)

        cube_xy, target_xy = spawns[ep]
        reset_episode(scene, so101, cube, target_zone, table_height, cube_xy, target_xy,
                      scene_perturbation, sphere_entities)
        recorder = VideoRecorder(video_root, f"ep{ep:03d}", crf=args.video_crf) if ep in video_eps else None

        traj.clear()
        t_ep = time.perf_counter()
        try:
            r = run_rollout(agent, scene, so101, cube, target_zone, training_cams, table_height,
                            perturbation, ep=ep, max_steps=args.max_steps, metric_cfg=metric_cfg,
                            traj=traj, recorder=recorder,
                            witness_cams=witness_cams, witness_every=args.witness_every,
                            probe_cams=probe_cams, title=title)
        except BaseException:
            if recorder is not None:
                recorder.abort()
            raise
        ep_sec = time.perf_counter() - t_ep

        primary = r["success_strict"] if args.success_metric == "strict" else r["success_carry"]
        row = {
            "episode": ep, "ep_seed": ep_seed,
            "checkpoint_id": args.checkpoint_id or Path(args.checkpoint).name,
            "train_seed": args.train_seed, "env_seed": args.seed,
            "n_action_steps": args.n_action_steps,
            "success": bool(primary),
            **r,
            "cube_x": round(float(cube_xy[0]), 5), "cube_y": round(float(cube_xy[1]), 5),
            "target_x": round(float(target_xy[0]), 5), "target_y": round(float(target_xy[1]), 5),
            "cube_xy": [float(cube_xy[0]), float(cube_xy[1])],
            "target_xy": [float(target_xy[0]), float(target_xy[1])],
            **sphere_geometry(scene_perturbation.spheres, cube_xy, target_xy),
            "sec": round(ep_sec, 2),
        }

        # Write trajectory and video before marking the episode complete in JSONL/CSV.
        traj.save(traj_parts_dir / f"ep{ep:04d}.npz")
        if recorder is not None:
            files = recorder.finalize("pass" if row["success"] else "fail")
            append_manifest(video_root, {
                "episode": ep, "success": row["success"], "failure_mode": row["failure_mode"],
                "steps": row["steps"], "terminated_reason": row["terminated_reason"],
                "cube_xy": row["cube_xy"], "target_xy": row["target_xy"], "files": files,
            }, run_info)

        records_by_ep[ep] = row
        with open(partial_jsonl, "a") as fj:
            fj.write(json.dumps(row, default=lambda o: o.item()) + "\n")
            fj.flush()
            os.fsync(fj.fileno())
        with open(partial_csv, "a", newline="") as fc:
            w = csv.DictWriter(fc, fieldnames=list(row.keys()))
            if fc.tell() == 0:
                w.writeheader()
            w.writerow(row)
            fc.flush()
            os.fsync(fc.fileno())

        res = "PASS ✓" if row["success"] else "FAIL ✗"
        print(f"{ep:4d}  {res:>7}  {row['failure_mode']:<26} {row['steps']:>5}  "
              f"{row['n_replans']:>7}   ({ep_sec:.1f}s)", flush=True)

    #      Completeness: never write a partial run under the final name
    records = [records_by_ep[e] for e in selected if e in records_by_ep]
    if len(records) != len(selected):
        sys.exit(f"[fatal] Recorded {len(records)} episodes, expected {len(selected)}. "
                 f"Partial results left in {partial_csv}.")

    tmp_csv = out_csv.with_suffix(".tmp.csv")
    with open(tmp_csv, "w", newline="") as fc:
        w = csv.DictWriter(fc, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
        fc.flush()
        os.fsync(fc.fileno())
    tmp_csv.replace(out_csv)
    TrajLog.merge_parts(traj_parts_dir, selected, out_dir / "trajectories.npz")

    ep_times = [float(r["sec"]) for r in records]
    timing = {
        "wall_sec": round(time.perf_counter() - t_run, 1),
        "sec_per_episode_mean": round(float(np.mean(ep_times)), 3),
        "sec_per_episode_recorded": (
            round(float(np.mean([float(r["sec"]) for r in records if r["episode"] in video_eps])), 3)
            if video_eps else None
        ),
    }
    replay_check = _replay_check(records, args.reference_csv) if args.reference_csv else None
    summary = build_run_summary(records, args, perturbation, scene_perturbation, out_csv,
                                provenance, metric_cfg, matched_info, spawn_source, timing,
                                video_eps, replay_check, agent.chunk_size)
    write_run_summary(summary, out_dir)

    partial_csv.unlink(missing_ok=True)
    partial_jsonl.unlink(missing_ok=True)
    partial_meta.unlink(missing_ok=True)
    shutil.rmtree(traj_parts_dir, ignore_errors=True)


    n = len(records)
    print("\n" + "─" * 60)
    print(f"Condition           : k={args.n_action_steps}  {slug}")
    print(f"TSR (strict)        : {summary['tsr_strict']:.1%}")
    print(f"TSR (carry, legacy) : {summary['tsr_carry']:.1%}")
    print(f"P(reached) raw      : {summary['p_reached_raw']:.1%}")
    print(f"P(grasped) raw      : {summary['p_grasped_raw']:.1%}")
    print(f"Pushed successes    : {summary['pushed_successes']}")
    print(f"Failure modes       : {summary['failure_modes']}")
    print(f"Violations          : {summary['consistency_violations']}")
    print(f"Time                : {timing['wall_sec']} s ({timing['sec_per_episode_mean']} s/episode)")
    print("─" * 60)
    print(f"[ok] {out_csv}  (N={n}, success = {args.success_metric})")

# in case a process is stuck we don't want to block the whole sweep, so force exit after a grace period
def _exit_watchdog(code: int, seconds: float):
    """
    Genesis caches compiled kernels in an exit hook, which can hang on a
    headless machine. All results are already on disk when this runs, so give
    the hook `seconds` to finish, then force the process to exit. Otherwise one
    stuck process would block the whole sweep.
    """
    import threading

    def _force():
        print(f"[warn] Genesis did not exit within {seconds:.0f}s after the results were "
              f"saved; forcing exit (results are complete).", flush=True)
        os._exit(code)

    t = threading.Timer(seconds, _force)
    t.daemon = True
    t.start()


if __name__ == "__main__":
    _grace = float(os.environ.get("GENESIS_EXIT_TIMEOUT", "300"))
    try:
        main()
    except SystemExit as e:
        _exit_watchdog(e.code if isinstance(e.code, int) else (0 if e.code is None else 1), _grace)
        raise
    except BaseException:
        _exit_watchdog(1, _grace)
        raise
    _exit_watchdog(0, _grace)