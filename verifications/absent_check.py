"""
check_absent_tokens.py — is "absent camera" a DROPPED image token?

CPU-only (no GPU, no Genesis). The abs-* conditions (abs-top, abs-w+t,
abs-ctx, abs-wrist) assume the installed lerobot treats a missing
observation.images.<key> as a dropped image token. If the preprocessor or
model instead zero-fills the missing camera, abs-top is behaviourally
identical to no-top (black blank) and the blank-vs-dropped comparison
measures nothing. Smoke tests cannot catch a silent zero-fill: the run
completes and writes plausible numbers.

What it does, with your real checkpoint:
  1. Build a full observation dict (3 cameras) and run the preprocessor.
  2. Build the same dict with the named camera(s) OMITTED, run the
     preprocessor again.
  3. Verdict:
     (a) preprocessor errors on the missing key -> abs-* is UNSUPPORTED;
         drop the family from the sweep.
     (b) the missing key reappears in the preprocessed batch (zero-filled)
         -> ZERO-FILL: the abs-* family is invalid, drop it.
     (c) the key stays absent and the image-token layout is genuinely
         shorter/different -> DROPPED: keep the family.
  4. Confirm actions differ between "key omitted" and "key present with a
     black image" under the same flow-matching noise. Identical actions
     mean the model cannot distinguish the two conditions -> the headline
     comparison measures nothing even if tokens are dropped.

Accept the abs-* family ONLY if step 3 says DROPPED and step 4 shows a
difference. Exit code 0 = accepted, 1 = rejected/unsupported, 2 = the
check itself could not run.

Usage:
    python check_absent_tokens.py --checkpoint $CKPT [--device cpu]
    python check_absent_tokens.py --checkpoint $CKPT --absent top
    python check_absent_tokens.py --checkpoint $CKPT --absent wrist,top
    python check_absent_tokens.py --checkpoint $CKPT --absent context,wrist,top
"""
from __future__ import annotations

import argparse
import sys
import traceback

import numpy as np
import torch

try:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
except ImportError:
    print("[error] lerobot not installed or SmolVLA policy not found.")
    sys.exit(2)

IMG_RES = (256, 256)
ROLES = (("context", "camera1"), ("wrist", "camera2"), ("top", "camera3"))
CAMERA_KEYS = {"context": "camera1", "wrist": "camera2", "top": "camera3"}


def make_images(absent_keys: set[str], rng: np.random.Generator) -> dict:
    """Full observation: every camera present, the dropped ones as black images."""
    images = {}
    for role, key in ROLES:
        if key in absent_keys:
            images[key] = np.zeros((IMG_RES[0], IMG_RES[1], 3), dtype=np.uint8)
        else:
            images[key] = rng.integers(0, 256, size=(IMG_RES[0], IMG_RES[1], 3),
                                       dtype=np.uint8)
    return images

def to_obs(images: dict, joint_state: np.ndarray, instruction: str) -> dict:
    obs = {}
    for key, arr in images.items():
        t = torch.from_numpy(np.ascontiguousarray(arr)).float() / 255.0
        obs[f"observation.images.{key}"] = t.permute(2, 0, 1)
    obs["observation.state"] = torch.from_numpy(joint_state.copy()).float()
    obs["task"] = instruction
    return obs


def image_layout(batch: dict) -> dict:
    """Shapes of every image tensor in the preprocessed batch (token-layout proxy)."""
    return {k: tuple(v.shape) for k, v in batch.items()
            if k.startswith("observation.images.")}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--instruction",
                    default="Pick up the red block and place it on the green target.")
    ap.add_argument("--absent", default="top",
                    help="Comma-separated camera roles to drop: top, wrist, context. "
                         "Examples: 'top', 'wrist,top', 'context,wrist,top'. "
                         "Run once per combination used in the sweep.")
    args = ap.parse_args()

    # Parse comma-separated camera roles
    absent_roles = [r.strip() for r in args.absent.split(",") if r.strip()]
    valid_roles = set(CAMERA_KEYS.keys())
    for role in absent_roles:
        if role not in valid_roles:
            print(f"[error] Unknown camera role '{role}'. Valid: {sorted(valid_roles)}")
            sys.exit(2)
    absent_keys = {CAMERA_KEYS[r] for r in absent_roles}

    rng = np.random.default_rng(0)
    joint_state = np.zeros(6, dtype=np.float32)
    joint_state[5] = 0.8

    print(f"[info] Loading {args.checkpoint} on {args.device}")
    print(f"[info] Absent cameras: {absent_roles} -> keys {sorted(absent_keys)}")
    policy = SmolVLAPolicy.from_pretrained(args.checkpoint, device=args.device)
    policy.eval()
    cfg = policy.config
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=args.checkpoint)

    #      Step 1+2: preprocess full vs missing-camera obs
    # One image set for both: the missing-camera obs is the full obs minus the
    # absent keys, so remaining camera images, joint state and noise are identical.
    full = make_images(absent_keys, rng)
    missing = {k: v for k, v in full.items() if k not in absent_keys}
    obs_full = to_obs(full, joint_state, args.instruction)
    obs_missing = to_obs(missing, joint_state, args.instruction)
    try:
        batch_full = preprocessor(obs_full)
    except Exception as e:
        print(f"[error] Preprocessor failed on the FULL obs (check the script): {e!r}")
        sys.exit(2)
    try:
        batch_missing = preprocessor(obs_missing)
    except Exception as e:
        print(f"[verdict] UNSUPPORTED: the preprocessor errors on a missing camera "
              f"({e!r}). The abs-* family must be dropped from the sweep "
              f"(keep no-top/no-wrist/no-context as the missing-information conditions).")
        sys.exit(1)

    layout_full = image_layout(batch_full)
    layout_missing = image_layout(batch_missing)
    print(f"[info] full batch image tensors      : {layout_full}")
    print(f"[info] missing-camera batch image tensors: {layout_missing}")

    # Check that ALL absent keys are still absent (not zero-filled)
    zero_filled = []
    for key in absent_keys:
        full_key = f"observation.images.{key}"
        if full_key in batch_missing:
            filled = batch_missing[full_key]
            is_zero = bool(torch.all(filled == 0)) if torch.is_tensor(filled) else None
            zero_filled.append((full_key, is_zero))

    if zero_filled:
        details = ", ".join(f"'{k}' (all-zeros={z})" for k, z in zero_filled)
        print(f"[verdict] ZERO-FILL: {details} PRESENT in the preprocessed batch. "
              f"The model sees a blank image, not a dropped token. Drop the "
              f"abs-* family. Do NOT 'fix' this by passing blank images instead — "
              f"that changes the condition definition.")
        sys.exit(1)

    absent_names = ", ".join(f"observation.images.{k}" for k in sorted(absent_keys))
    print(f"[ok] {absent_names} stay ABSENT after preprocessing (dropped, not zero-filled).")
    
    #      Token-count evidence, if the vision tower is reachable
    try:
        import json
        vis_cfg = getattr(cfg, "vision_backbone", None) or getattr(cfg, "vla_cfg", None)
        print(f"[info] policy config camera/token fields: "
              f"{json.dumps({k: str(v) for k, v in vars(cfg).items() if 'cam' in k.lower() or 'token' in k.lower() or 'patch' in k.lower()})}")
        if vis_cfg is not None:
            print(f"[info] vision config: {vis_cfg}")
    except Exception:
        pass
    if layout_full != layout_missing:
        print(f"[ok] image-tensor layout differs between {len(ROLES)}-camera and "
              f"{len(ROLES) - len(absent_keys)}-camera batches: the token layout is genuinely different.")

    #      Step 4: do actions differ (omitted vs black-present), same noise?
    try:
        with torch.no_grad():
            noise = policy.model.sample_noise(
                (1, cfg.chunk_size, cfg.max_action_dim), args.device)
            chunk_missing = policy.predict_action_chunk(batch_missing, noise=noise.clone())
            chunk_black = policy.predict_action_chunk(batch_full, noise=noise.clone())
    except Exception as e:
        print(f"[error] could not run the action comparison ({e!r}); "
              f"the check itself could not complete.")
        traceback.print_exc()
        sys.exit(2)

    a_m = chunk_missing.detach().cpu().numpy()
    a_b = chunk_black.detach().cpu().numpy()
    max_diff = float(np.abs(a_m - a_b).max())
    print(f"[info] max |action(dropped) - action(black-present)| = {max_diff:.6f}")
    if max_diff == 0.0:
        print("[verdict] REJECTED: actions are IDENTICAL between the dropped token "
              "and a black image — the abs-* conditions measure nothing. Drop the "
              "family (or investigate why the model ignores camera count).")
        sys.exit(1)
    print("[verdict] ACCEPTED: the absent camera(s) are genuinely dropped tokens AND "
          "the policy's actions differ from the black-image control. The abs-* "
          "family may run in the campaign.")
    sys.exit(0)


if __name__ == "__main__":
    main()