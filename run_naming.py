"""
run_naming.py
--------------
Central naming policy so every dataset, checkpoint, and eval run lands
under its own clearly-labeled folder, and NOTHING from a previous run
(e.g. your existing demos/, outputs/, results/ trees) can ever be
silently overwritten.

Directory layout under one run root:

    runs/<tag>/
        data/<dataset_slug>/lerobot/                   # two_camera_setup.py / oracle_direct.py output
        train/<checkpoint_id>/                         # finetune.py output
        matched_eval_set.json                          # generate_matched_eval_set.py output
        eval/[<checkpoint_id>/]k<K>/<condition_slug>/  # zeroshot_eval.py output
            zeroshot.csv
            run_summary.json
            trajectories.npz
            videos/presentation/...
            videos/policy/...
            videos/witness/...

Every script that writes data now accepts --run_root <tag>. When set, it
derives all output paths from this module instead of a hardcoded default,
and refuses to overwrite anything that already exists unless --overwrite
is also passed. An explicit --out / --out_dir / --output_dir still wins
over the derived path, so nothing here breaks a fully manual workflow.

Slugs are intentionally short (a few words, hyphenated) but derived
directly from the actual perturbation parameters, not a hand-maintained
label — so a new perturbation combination always gets SOME reasonable
slug instead of crashing, even if it's not as pretty as a hand-tuned one.
"""
from __future__ import annotations

import os
import re
from datetime import date
from pathlib import Path

# ── Short human-readable tags for known perturbation values ────────────────
# Anything not listed here falls back to _slugify() of the raw label, so
# adding a new BLACKOUT_MODE / sphere preset / cube position never breaks
# this file — it just produces a slightly uglier (but still short) slug
# until someone adds a nicer entry below.

_BLACKOUT_SLUGS = {
    "none": "nominal", "3-cam": "nominal",
    "context_only": "ctx-only", "wrist_only": "wrist-only", "top_only": "top-only",
    "no_top": "no-top", "no_wrist": "no-wrist", "no_context": "no-ctx",
    "absent_top": "abs-top", "absent_context": "abs-ctx", "absent_wrist": "abs-wrist",
    "absent_all": "abs-all",
    "absent_wrist_top": "abs-w+t", "absent_context_top": "abs-c+t",
    "absent_wrist_context": "abs-w+c",
    "3rd_black": "ctx-black", "all_black": "all-black",
}

_CUBE_POS_SLUGS = {
    "near_left": "cpos-nearL", "far_left": "cpos-farL",
    "near_right": "cpos-nearR", "far_right": "cpos-farR",
    "workspace_edge": "cpos-edge", "target_shift": "tpos-shift",
    "close_to_target": "cpos-closeT",
    # "nominal" deliberately omitted — contributes nothing to the slug
}

_SPHERE_SLUGS = {
    "single_left": "sph-1L", "single_right": "sph-1R",
    "two_flanking": "sph-2flank", "high_clutter": "sph-clutter3",
    "near_target": "sph-nearT", "color_match": "sph-colormatch",
    "two_flanking_ghost": "sph-2flank-ghost", "color_match_ghost": "sph-colormatch-ghost",
}
# SPHERE_PRESETS produce SphereConfig objects whose own .label is per-sphere
# ("flank_left", "flank_right", ...), not the preset name ("two_flanking").
# This maps the exact combination of per-sphere labels a preset produces
# back to the preset's short slug above, so scene_perturbation_slug() can
# recognize "this scene's spheres ARE the two_flanking preset" even though
# it only ever sees the individual SphereConfig objects, not the preset name.
_SPHERE_LABEL_COMBO_TO_PRESET = {
    ("distractor_left",):                      "single_left",
    ("distractor_right",):                     "single_right",
    ("flank_left", "flank_right"):             "two_flanking",
    ("clutter_a", "clutter_b", "clutter_c"):   "high_clutter",
    ("near_target",):                          "near_target",
    ("red_match",):                            "color_match",
    ("flank_left_ghost", "flank_right_ghost"): "two_flanking_ghost",
    ("red_match_ghost",):                      "color_match_ghost",
}

# Wrist keeps the legacy one-letter prefix ("wpos+3.0cm", "wtilt+10") so old
# folders still resolve. Context/top use longer prefixes: a one-letter "c"
# would make a context-camera shift ("cpos+1.5cm") look like a cube-position
# preset ("cpos-nearL").
_CAM_PREFIX = {"wrist": "w", "context": "ctx", "top": "top"}

# Input-slot swaps (all cameras present, two views exchanged).
_SLOT_SLUGS = {"swap_wrist_top": "swap-wt", "swap_context_wrist": "swap-cw",
               "swap_context_top": "swap-ct"}


def _cm(metres: float) -> str:
    """3.0 -> '3.0' (legacy one-decimal form), 0.75 -> '0.75' (no rounding to 0.8)."""
    cm = round(metres * 100, 4)
    return f"{cm:.1f}" if round(cm, 1) == cm else f"{cm:g}"


def _slugify(text: str, max_len: int = 24) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text[:max_len] or "x"


def camera_perturbation_slug(perturbation) -> str:
    """Short slug for a CameraPerturbation: blackout mode + position/tilt offsets."""
    parts = [_BLACKOUT_SLUGS.get(perturbation.blackout_mode,
                                  _slugify(perturbation.blackout_mode))]

    
    if perturbation.position_target is not None:
        dx, dy, dz = perturbation.position_offset
        nonzero = [(ax, v) for ax, v in zip("xyz", (dx, dy, dz)) if v != 0.0]
        t = _CAM_PREFIX[perturbation.position_target]
        if len(nonzero) <= 1 and (not nonzero or nonzero[0][0] == "x"):
            # Single x-axis offset: keep the legacy slug ("wpos+3.0cm") so
            # earlier campaigns' folders still resolve.
            sign = "-" if dx < 0 else "+"
            parts.append(f"{t}pos{sign}{_cm(abs(dx))}cm")
        else:
            # Any y/z or multi-axis offset: encode every axis, so a 3 cm x
            # shift and a 3 cm y shift can never share a folder.
            axes = "".join(f"{ax}{'-' if v < 0 else '+'}{_cm(abs(v))}" for ax, v in nonzero)
            parts.append(f"{t}pos{axes}cm")

    if perturbation.tilt_target is not None:
        sign = "+" if perturbation.tilt_deg >= 0 else ""
        # :g keeps "10" for integers (legacy) but no longer rounds 2.5 -> "2"
        parts.append(f"{_CAM_PREFIX[perturbation.tilt_target]}tilt{sign}{perturbation.tilt_deg:g}")

    fill = getattr(perturbation, "blank_fill", "black")
    slots = getattr(perturbation, "camera_slots", "none")

    if fill != "black" and parts[0] != "nominal":
            parts[0] = f"{parts[0]}-{fill}"
    if slots != "none":
        parts.append(_SLOT_SLUGS.get(slots, _slugify(slots)))
    

    return "_".join(p for p in parts if p and p != "nominal") or "nominal"


def scene_perturbation_slug(scene_perturbation) -> str:
    """Short slug for a ScenePerturbation: cube color + position preset + spheres + prompt."""
    import hashlib
    from scene_params import CUBE_COLORS, language_instruction_for

    parts = []
    if scene_perturbation.cube_color != "red":
        parts.append(f"cube-{scene_perturbation.cube_color}")

    preset = scene_perturbation.cube_position_preset
    if preset is not None and preset != "nominal":
        parts.append(_CUBE_POS_SLUGS.get(preset, _slugify(f"cpos-{preset}")))

    if scene_perturbation.spheres:
        label_combo = tuple(s.label for s in scene_perturbation.spheres)
        matched_preset = _SPHERE_LABEL_COMBO_TO_PRESET.get(label_combo)
        if matched_preset is not None:
            parts.append(_SPHERE_SLUGS[matched_preset])
        else:
            n = len(scene_perturbation.spheres)
            hint = _slugify(scene_perturbation.spheres[0].label, max_len=10)
            parts.append(f"sph-{n}custom-{hint}")

    override = getattr(scene_perturbation, "instruction_override", None)
    if override is not None and override != language_instruction_for(scene_perturbation.cube_color):
        color_match = next(
            (c for c in CUBE_COLORS if language_instruction_for(c) == override), None
        )
        if color_match is not None:
            parts.append(f"prompt-{color_match}")
        else:
            h = hashlib.sha256(override.encode()).hexdigest()[:6]
            parts.append(f"prompt-{_slugify(override, max_len=12)}-{h}")

    return "_".join(parts)


def condition_slug(camera_perturbation, scene_perturbation) -> str:
    """
    Full short slug for one eval condition, combining both perturbation
    axes, e.g. 'wrist-only', 'wpos+3.0cm', 'nominal_sph-colormatch'.
    """
    cam = camera_perturbation_slug(camera_perturbation)
    scn = scene_perturbation_slug(scene_perturbation)
    combined = "_".join(p for p in [cam, scn] if p and p != "nominal")
    return combined or "nominal"


def run_root(tag: str, base: str | None = None) -> Path:
    """
    One root directory per experiment campaign, e.g. runs/icra-final/.

    IMPORTANT: this does NOT include today's date. An earlier version of
    this function prefixed the path with date.today(), which meant the
    exact same --run_root tag resolved to a DIFFERENT path depending on
    what day you ran it — silently breaking every cross-day comparison
    in a multi-day campaign (dataset generated on day 1, evaluated on
    day 3, analyzed on day 5 would each compute a different root). The
    tag alone now determines the path, so it is stable for the life of
    the campaign no matter how many days it spans.

    If you want a date recorded somewhere, put it in the tag yourself
    (e.g. --run_root icra-final-2026-09-05) — that's a deliberate choice
    you make once, not something recomputed on every invocation.

    Nothing under here can collide with your pre-existing demos/,
    outputs/, or results/ trees from before this naming convention
    existed.
    """
    if base is None:
        base = os.environ.get("ICRA_RUNS_DIR", "runs")
    safe_tag = _slugify(tag, max_len=60)
    root = Path(base) / safe_tag
    # One-time, purely informational marker — never used for addressing,
    # so it can never cause a path mismatch. Just a human-readable record
    # of when this campaign's root was first touched.
    marker = root / ".created_at"
    if not marker.exists():
        root.mkdir(parents=True, exist_ok=True)
        marker.write_text(date.today().isoformat() + "\n")
    return root

def horizon_dir_name(n_action_steps: int) -> str:
    """Folder name for an execution horizon, e.g. k50 (open loop) / k10."""
    return f"k{int(n_action_steps)}"


def eval_paths(root: Path, slug: str, n_action_steps: int | None = None,
               checkpoint_id: str | None = None) -> dict:
    base = root / "eval"
    if checkpoint_id:
        base = base / _slugify(checkpoint_id, max_len=40)
    if n_action_steps is not None:
        base = base / horizon_dir_name(n_action_steps)
    cond_dir = base / slug
    return {
        "dir":                cond_dir,
        "csv":                cond_dir / "zeroshot.csv",
        "policy_video_dir":   cond_dir / "videos" / "policy",
        "witness_video_dir":  cond_dir / "videos" / "witness",
    }


def dataset_dir(root: Path, dataset_slug: str) -> Path:
    return root / "data" / dataset_slug / "lerobot"


def train_dir(root: Path, checkpoint_id: str) -> Path:
    return root / "train" / checkpoint_id


def matched_eval_set_path(root: Path) -> Path:
    return root / "matched_eval_set.json"


def refuse_if_exists(path: Path, what: str, overwrite: bool):
    """
    Common overwrite guard used by every script in this project. Checks
    both a file path and a directory path (existence + non-empty for
    directories, so an empty pre-created folder doesn't trigger a false
    refusal).
    """
    exists = path.is_file() or (path.is_dir() and any(path.iterdir()))
    if exists and not overwrite:
        raise SystemExit(
            f"[error] {what} already exists at {path} and is non-empty. "
            f"Refusing to overwrite existing data. Pass --overwrite if you "
            f"really mean to replace it, or choose a different --run_root "
            f"/ output path so old data is never silently lost."
        )