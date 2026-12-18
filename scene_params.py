"""
scene_params.py
----------------
Shared constants and helpers for scene construction, color/instruction
lookups, perturbation-condition logic, and the two perturbation config
objects used by two_camera_setup.py, oracle_direct.py, and zeroshot_eval.py.
 
  CameraPerturbation  - blackout mode, camera position shift, tilt angle.
  ScenePerturbation   - cube color, fixed spawn preset, distractor spheres.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple, List
import numpy as np

#                                                                           
#!  Image resolution - single source of truth (training cameras)
#                                                                           
IMG_RES     = (256, 256)    # (H, W)  - TRAINING cameras
WITNESS_RES = (1280, 720)   # (H, W)  - witness cameras (never in dataset)


#                                                                           
#!  Cube color → (RGB, instruction word) lookup
#                                                                           
CUBE_COLORS = {
    "red":    {"rgb": (1.0, 0.0, 0.0), "word": "red"},
    "blue":   {"rgb": (0.0, 0.0, 1.0), "word": "blue"},
    "green":  {"rgb": (0.0, 1.0, 0.0), "word": "green"},
    "yellow": {"rgb": (1.0, 1.0, 0.0), "word": "yellow"},
}

DEFAULT_CUBE_COLOR = "red"


def language_instruction_for(cube_color: str = DEFAULT_CUBE_COLOR) -> str:
    """Return the SmolVLA language instruction for a given cube color."""
    entry = CUBE_COLORS.get(cube_color, CUBE_COLORS[DEFAULT_CUBE_COLOR])
    return f"Pick up the {entry['word']} block and place it on the green target."


#                                                                           
#  Named cube spawn presets
#
#  Each entry gives a *fixed* (cube_xy, target_xy) pair, bypassing the
#  oracle's normal rejection-sampling randomisation.  Use
#  cube_position_preset inside ScenePerturbation to select one.
#
#  Layout:
#      "nominal"          - centre of the training distribution (no OOD)
#      "near_left/right"  - moderate lateral shift
#      "far_left/right"   - large lateral shift (near IK boundary)
#      "workspace_edge"   - cube near the far reach of the arm
#      "target_shift"     - target relocated; cube at nominal centre
#      "close_to_target"  - cube starts very close to the target zone
#                                                                           
CUBE_POSITIONS: dict[str, dict] = {
    # in-distribution anchor - MUST match the random-sampling centre used by
    # ScenePerturbation.resolve_spawn()'s no-preset branch ((0.24, 0.00), see
    # below) and build_environment()'s hardcoded initial cube pose in
    # two_camera_setup.py. Previously this was (0.25, 0.00), a ~1cm silent
    # mismatch that made "nominal" not actually represent the distribution
    # the unperturbed/random condition is drawn from, and skewed every
    # cube-displacement-from-nominal figure (fig7's cube_pos_cm axis) by
    # that same ~1cm.
    "nominal":        {"cube_xy": (0.24,  0.00), "target_xy": (0.15, -0.15)},
    # lateral shifts  (OOD)
    "near_left":      {"cube_xy": (0.20,  0.12), "target_xy": (0.15, -0.15)},
    "far_left":       {"cube_xy": (0.30,  0.14), "target_xy": (0.15, -0.15)},
    "near_right":     {"cube_xy": (0.20, -0.13), "target_xy": (0.15, -0.15)},
    "far_right":      {"cube_xy": (0.30, -0.14), "target_xy": (0.15, -0.15)},
    # reach extremes
    "workspace_edge": {"cube_xy": (0.32,  0.00), "target_xy": (0.15, -0.15)},
    # target relocated (cube stays at nominal centre (0.24, 0.00))
    "target_shift":   {"cube_xy": (0.24,  0.00), "target_xy": (0.05, -0.22)},
    # cube close to target (~7.2 cm away, outside the 5 cm target_radius)
    "close_to_target":{"cube_xy": (0.19, -0.09), "target_xy": (0.15, -0.15)},
}

# Backwards-compatibility alias used in some analysis scripts
OOD_POSITIONS = CUBE_POSITIONS


# Random-spawn distribution (used when no cube_position_preset is set). These
# are the SINGLE SOURCE OF TRUTH for the spawn distribution: resolve_spawn()
# samples from them, oracle_direct.py records them in generation_manifest.json,
# and finetune.py fails loudly if a dataset's manifest disagrees with them
# (guard against dataset <-> current-code drift).
RANDOM_SPAWN_CENTRE_CUBE   = (0.24, 0.00)   # matches CUBE_POSITIONS["nominal"]["cube_xy"]
RANDOM_SPAWN_CENTRE_TARGET = (0.15, -0.15)  # matches CUBE_POSITIONS["nominal"]["target_xy"]
RANDOM_SPAWN_JITTER_CUBE   = 0.04           # ± m, per axis (uniform)
RANDOM_SPAWN_JITTER_TARGET = 0.05           # ± m, per axis (uniform)
RANDOM_SPAWN_MIN_SEP       = 0.12           # m, cube-target rejection distance

SPAWN_SAMPLING = {
    "cube_centre_xy":   list(RANDOM_SPAWN_CENTRE_CUBE),
    "target_centre_xy": list(RANDOM_SPAWN_CENTRE_TARGET),
    "jitter_cube_m":    RANDOM_SPAWN_JITTER_CUBE,
    "jitter_target_m":  RANDOM_SPAWN_JITTER_TARGET,
    "min_sep_m":        RANDOM_SPAWN_MIN_SEP,
}


#                                                                           
#!  Distractor sphere configuration
#                                                                           

@dataclass
class SphereConfig:
    """
    Describes one distractor sphere placed on the table.
 
    Parameters
    ----------
    xy : (float, float)
        World-frame (x, y) centre position. build_environment() places the
        sphere just above the table surface automatically.
    radius : float
        Sphere radius in metres.  0.02-0.04 m is visually salient but
        small enough not to obstruct most grasps.
    color : (R, G, B) floats in [0, 1]
        Surface colour passed to gs.surfaces.Rough.
    mass_kg : float
        Mass used for the Rigid material.  Set to 0.0 for a fixed sphere
        (does not roll when touched).  Non-zero makes it dynamic.
    friction : float
        Surface friction coefficient.
    label : str
        Human-readable label for logging and file-naming.
    """
    xy:       Tuple[float, float] = (0.10, 0.10)
    radius:   float               = 0.025
    color:    Tuple[float, float, float] = (0.8, 0.5, 0.0)   # orange
    mass_kg:  float               = 0.05     # >0 → dynamic; 0 → fixed
    friction: float               = 1.0
    label:    str                 = "sphere"
    collision: bool               = True


#! Ready-made sphere layouts 
# Each entry is a list of SphereConfig objects to pass to build_environment().
SPHERE_PRESETS: dict[str, List[SphereConfig]] = {
    # No distractors - baseline / nominal
    "none": [],

    # One orange sphere left of the cube path
    "single_left": [
        SphereConfig(xy=(0.18,  0.10), radius=0.025, color=(0.9, 0.45, 0.0),
                     label="distractor_left"),
    ],

    # One orange sphere right of the cube path
    "single_right": [
        SphereConfig(xy=(0.18, -0.10), radius=0.025, color=(0.9, 0.45, 0.0),
                     label="distractor_right"),
    ],

    # Two spheres flanking the typical cube→target corridor
    "two_flanking": [
        SphereConfig(xy=(0.20,  0.09), radius=0.025, color=(0.9, 0.45, 0.0),
                     label="flank_left"),
        SphereConfig(xy=(0.20, -0.09), radius=0.025, color=(0.6, 0.0,  0.8),
                     label="flank_right"),
    ],

    # Three spheres scattered across the workspace - high-clutter condition
    "high_clutter": [
        SphereConfig(xy=(0.18,  0.11), radius=0.025, color=(0.9, 0.45, 0.0),
                     label="clutter_a"),
        SphereConfig(xy=(0.22, -0.10), radius=0.022, color=(0.1, 0.5,  0.9),
                     label="clutter_b"),
        SphereConfig(xy=(0.12, -0.05), radius=0.028, color=(0.2, 0.8,  0.2),
                     label="clutter_c"),
    ],

    # One large sphere close to the target zone (tests final-placement OOD)
    "near_target": [
        SphereConfig(xy=(0.12, -0.18), radius=0.030, color=(0.8, 0.1,  0.1),
                     label="near_target"),
    ],

    # Same colour as the cube - maximum visual confusion
    "color_match": [
        SphereConfig(xy=(0.20,  0.08), radius=0.025, color=(1.0, 0.0, 0.0),
                     label="red_match"),
    ],

    # Visual-only twins (collision=False)
    "two_flanking_ghost": [
        SphereConfig(xy=(0.20,  0.09), radius=0.025, color=(0.9, 0.45, 0.0),
                     label="flank_left_ghost", collision=False),
        SphereConfig(xy=(0.20, -0.09), radius=0.025, color=(0.6, 0.0,  0.8),
                     label="flank_right_ghost", collision=False),
    ],
    "color_match_ghost": [
        SphereConfig(xy=(0.20,  0.08), radius=0.025, color=(1.0, 0.0, 0.0),
                     label="red_match_ghost", collision=False),
    ],
}



#                                                                           
#  ScenePerturbation - top-level experiment config
#
#  Bundles the three scene-level perturbation axes so callers only need to
#  pass one object instead of multiple loose kwargs.
#                                                                           

@dataclass
class ScenePerturbation:
    """
    Top-level perturbation config for one experimental condition.
 
    cube_color : str
        Key into CUBE_COLORS.  Changing this simultaneously changes the
        rendered block colour AND the language instruction passed to the
        policy.  Defaults to "red" (matches the training distribution).
 
    cube_position_preset : str or None
        Key into CUBE_POSITIONS that fixes the cube and target XY
        coordinates for every episode.  When None (default) the oracle's
        normal rejection-sampling randomisation is used instead.
 
    spheres : list[SphereConfig]
        Distractor spheres to add to the scene.  Pass [] for no
        distractors.  Use SPHERE_PRESETS[name] for predefined layouts.
 
    Examples
    --------
    # Nominal (no perturbation)
    ScenePerturbation()
 
    # Change cube to blue
    ScenePerturbation(cube_color="blue")
 
    # Fix cube at workspace_edge OOD position
    ScenePerturbation(cube_position_preset="workspace_edge")
 
    # Add two flanking spheres
    ScenePerturbation(spheres=SPHERE_PRESETS["two_flanking"])
 
    # Combined: yellow cube, far_left position, high clutter
    ScenePerturbation(
        cube_color="yellow",
        cube_position_preset="far_left",
        spheres=SPHERE_PRESETS["high_clutter"],
    )
    """
    cube_color:             str                    = DEFAULT_CUBE_COLOR
    cube_position_preset:   Optional[str]          = None
    spheres:                List[SphereConfig]     = field(default_factory=list)
    instruction_override:   Optional[str]          = None

    def __post_init__(self):
        if self.cube_color not in CUBE_COLORS:
            raise ValueError(
                f"cube_color must be one of {list(CUBE_COLORS)}, "
                f"got {self.cube_color!r}"
            )
        if (self.cube_position_preset is not None
                and self.cube_position_preset not in CUBE_POSITIONS):
            raise ValueError(
                f"cube_position_preset must be one of "
                f"{list(CUBE_POSITIONS)} or None, "
                f"got {self.cube_position_preset!r}"
            )

    @property
    def label(self) -> str:
        """Short human-readable tag for file-naming and logging."""
        parts = []
        if self.cube_color != DEFAULT_CUBE_COLOR:
            parts.append(f"color={self.cube_color}")
        if self.cube_position_preset is not None:
            parts.append(f"pos={self.cube_position_preset}")
        sphere_labels = [s.label for s in self.spheres]
        if sphere_labels:
            parts.append("spheres=" + "+".join(sphere_labels))
        if self.instruction_override is not None:
            parts.append(f"prompt={self.instruction_override!r}")
        return "_".join(parts) if parts else "nominal"

    @property
    def language_instruction(self) -> str:
        if self.instruction_override is not None:
            return self.instruction_override
        return language_instruction_for(self.cube_color)

    def as_dict(self) -> dict:
        """Structured description, stored in run_summary.json for analysis."""
        return {
            "cube_color": self.cube_color,
            "cube_position_preset": self.cube_position_preset,
            "instruction_override": self.instruction_override,
            "spheres": [
                {"label": s.label, "xy": list(s.xy), "radius": s.radius,
                 "collision": s.collision, "mass_kg": s.mass_kg}
                for s in self.spheres
            ],
        }

    def resolve_spawn(
        self,
        rng: np.random.Generator,
        min_sep: float = RANDOM_SPAWN_MIN_SEP,
        max_tries: int = 50,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (cube_xy, target_xy) as (2,) float arrays.

        If cube_position_preset is set, returns the fixed values from
        CUBE_POSITIONS with no randomisation. Otherwise draws uniformly
        around the RANDOM_SPAWN_* centres and retries until cube and target
        are at least min_sep apart.
        """
        if self.cube_position_preset is not None:
            preset = CUBE_POSITIONS[self.cube_position_preset]
            return (
                np.array(preset["cube_xy"],   dtype=float),
                np.array(preset["target_xy"], dtype=float),
            )

        # Randomised spawn: jitter ±4 cm for cube, ±5 cm for target.
        # Rejection-sample until the two objects are not overlapping.
        for _ in range(max_tries):
            cube_xy   = (np.array(RANDOM_SPAWN_CENTRE_CUBE)
                         + rng.uniform(-RANDOM_SPAWN_JITTER_CUBE, RANDOM_SPAWN_JITTER_CUBE, 2))
            target_xy = (np.array(RANDOM_SPAWN_CENTRE_TARGET)
                         + rng.uniform(-RANDOM_SPAWN_JITTER_TARGET, RANDOM_SPAWN_JITTER_TARGET, 2))
            if np.linalg.norm(cube_xy - target_xy) >= min_sep:
                return cube_xy, target_xy

        # Fallback if rejection sampling exhausted (should be extremely rare)
        return (np.array(RANDOM_SPAWN_CENTRE_CUBE),
                np.array(RANDOM_SPAWN_CENTRE_TARGET))


# Convenience instance: no perturbation applied
NOMINAL_SCENE = ScenePerturbation()


#                                                                           
#!  Home-pose perturbation (robot_initial_state axis)
#                                                                           
def perturb_home_pose(
    home_pose: np.ndarray,
    sigma: float,
    rng: np.random.Generator | None = None,
    clip: float = 0.15,
) -> np.ndarray:
    """Add clipped Gaussian noise to home_pose. sigma <= 0 → unchanged."""
    if sigma <= 0.0:
        return home_pose.copy()
    rng = rng or np.random.default_rng()
    noise = np.clip(rng.normal(0.0, sigma, size=home_pose.shape), -clip, clip)
    return home_pose + noise


#                                                                           
# ! Camera blackout helpers
#
#  "Blackout" modes zero out a camera's pixel values but still pass the
#  tensor to the policy.  "Absent" modes drop the tensor entirely; the
#  policy receives no input for that camera slot.
#                                                                           
BLACKOUT_MODES = {
    # No modification
    "none", "3-cam", 

    # Legacy alias: context camera zeroed (kept for backwards compatibility)
    "3rd_black", 

    # All cameras zeroed
    "all_black",

    # Single-camera-only: only the named camera is non-zero
    "wrist_only", "context_only", "top_only", 

    # Two-camera: one camera zeroed
    "no_top", "no_wrist", "no_context",

    # Absent: tensor dropped entirely for the named camera(s)
    "absent_wrist", "absent_context", "absent_top",
    "absent_all", 
    "absent_wrist_top",     
    "absent_context_top",     
    "absent_wrist_context",        
}

# Maps SmolVLA camera key to human-readable role name
_CAM_ROLE = {"camera1": "context", "camera2": "wrist", "camera3": "top"}

_ROLE_KEY = {v: k for k, v in _CAM_ROLE.items()}

# Input-slot routing: all three cameras are rendered (and perturbed) as usual,
# then two of them are fed into each other's policy input slot. Information is
# complete; only WHICH slot carries WHICH view changes. Isolates "the model
# relies on slot order" from "information is missing" (absent_* modes).
CAMERA_SLOT_SWAPS = {
    "none":               None,
    "swap_wrist_top":     ("wrist", "top"),
    "swap_context_wrist": ("context", "wrist"),
    "swap_context_top":   ("context", "top"),
}

def is_camera_absent(cam_key: str, mode: str) -> bool:
    """Return True if this camera's tensor should be omitted entirely."""
    role = _CAM_ROLE.get(cam_key)
    if mode == "absent_all":
        return True
    if mode == f"absent_{role}":
        return True
    # Multi-absent modes: check if this role appears in the mode name
    if mode == "absent_wrist_top":
        return role in ("wrist", "top")
    if mode == "absent_context_top":
        return role in ("context", "top")
    if mode == "absent_wrist_context":
        return role in ("wrist", "context")
    return False

def is_camera_zeroed(cam_key: str, mode: str) -> bool:
    """
    Return True if this camera's pixels are REPLACED (blanked) by the mode,
    i.e. the rendered image is never seen by the policy. Callers use this to
    skip rendering entirely (pure speed-up: the policy receives exactly the
    same blank tensor it would have received after render + blank).
    """
    if mode not in BLACKOUT_MODES:
        raise ValueError(f"Unknown camera_blackout_mode: {mode!r}")
    if mode in ("none", "3-cam") or mode.startswith("absent_"):
        return False
    role = _CAM_ROLE.get(cam_key)
    if mode == "all_black":
        return True
    if mode == "3rd_black":
        return role == "context"
    if mode.endswith("_only"):                     # wrist_only / context_only / top_only
        return role != mode[: -len("_only")]
    if mode.startswith("no_"):                     # no_top / no_wrist / no_context
        return role == mode[len("no_"):]
    return False


# How a blanked camera is filled. "black" is the legacy behaviour (all
# zeros, which SmolVLA maps to -1 after its [0,1]->[-1,1] rescale). "gray"
# (constant 0.5 -> 0 after rescale) and "noise" (uniform RGB noise) are
# controls that separate "the information is missing" from "the input is a
# specific out-of-distribution image".
BLANK_FILLS = ("black", "gray", "noise")


def blank_frame(shape, fill: str = "black",
                rng: np.random.Generator | None = None) -> np.ndarray:
    """Return a uint8 HxWx3 blank image for a blanked camera."""
    if fill == "black":
        return np.zeros(shape, dtype=np.uint8)
    if fill == "gray":
        return np.full(shape, 128, dtype=np.uint8)
    if fill == "noise":
        rng = rng if rng is not None else np.random.default_rng()
        return rng.integers(0, 256, size=shape, dtype=np.uint8)
    raise ValueError(f"Unknown blank fill {fill!r}; choose from {BLANK_FILLS}")


def apply_camera_blackout(
    frame: np.ndarray, cam_key: str, mode: str = "none",
    fill: str = "black", rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Blank out frame pixels according to the blackout mode.

    Absent modes are not handled here; call is_camera_absent() first to
    decide whether to skip rendering altogether. With the default
    fill="black" this is bit-identical to the previous implementation.
    """
    if is_camera_zeroed(cam_key, mode):
        return blank_frame(frame.shape, fill, rng)
    return frame


#                                                                           
#!  CameraPerturbation 
#                                                                           
CameraTarget = Literal["context", "wrist", "top"]


@dataclass
class CameraPerturbation:
    """
    Camera-only perturbations: blackout, position shift, and tilt.
    Scene-level perturbations (cube color, spawn positions, spheres) live
    in ScenePerturbation above.
 
    blackout_mode : str
        One of BLACKOUT_MODES.  Controls which camera streams are zeroed
        or dropped before they reach the policy.

    position_target : str or None
        Which camera to shift ("context", "wrist", or "top").

    position_offset : (dx, dy, dz) in metres
        World-frame translation for context/top; gripper-link-frame translation for wrist

    tilt_target : str or None
        Which camera to tilt.

    tilt_deg : float
        Rotation angle in degrees. Axis depends on the camera:
        context -> world-Z yaw, top -> optical-axis roll,
        wrist -> gripper-link Z-axis rotation.
    """
    blackout_mode:    str                         = "none"
    position_target:  Optional[str]               = None
    position_offset:  Tuple[float, float, float]  = (0.0, 0.0, 0.0)
    tilt_target:      Optional[str]               = None
    # Rotation angle (deg); axis differs by camera:
    #   context -> world-Z yaw, top -> optical-axis roll, wrist -> gripper-link Z rotation.
    tilt_deg: float = 0.0
    tilt_deg:         float                       = 0.0
    blank_fill:       str                         = "black"   # see BLANK_FILLS
    camera_slots:     str                         = "none"    # see CAMERA_SLOT_SWAPS

    def __post_init__(self):
        if self.camera_slots not in CAMERA_SLOT_SWAPS:
            raise ValueError(f"camera_slots must be one of {list(CAMERA_SLOT_SWAPS)}, "
                             f"got {self.camera_slots!r}")
        if self.camera_slots != "none" and self.blackout_mode.startswith("absent_"):
            raise ValueError("camera_slots cannot be combined with absent_* modes "
                             "(the dropped token already shifts the slots)")
        if self.blackout_mode not in BLACKOUT_MODES:
            raise ValueError(
                f"blackout_mode must be one of {BLACKOUT_MODES}, "
                f"got {self.blackout_mode!r}"
            )
        if self.blank_fill not in BLANK_FILLS:
            raise ValueError(f"blank_fill must be one of {BLANK_FILLS}, got {self.blank_fill!r}")
        valid_targets = {None, "context", "wrist", "top"}
        if self.position_target not in valid_targets:
            raise ValueError(f"position_target must be one of {valid_targets}")
        if self.tilt_target not in valid_targets:
            raise ValueError(f"tilt_target must be one of {valid_targets}")

    @property
    def label(self) -> str:
        """Short human-readable tag for file-naming and logging."""
        parts = []
        if self.blackout_mode not in ("none", "3-cam"):
            parts.append(f"blackout={self.blackout_mode}")
        if self.position_target is not None:
            dx, dy, dz = self.position_offset
            parts.append(f"pos_{self.position_target}=({dx:.2f},{dy:.2f},{dz:.2f})")
        if self.tilt_target is not None:
            parts.append(f"tilt_{self.tilt_target}={self.tilt_deg:.1f}deg")
        if self.blank_fill != "black" and any(
                is_camera_zeroed(k, self.blackout_mode) for k in _CAM_ROLE):
            parts.append(f"fill={self.blank_fill}")
        if self.camera_slots != "none":
            parts.append(f"slots={self.camera_slots}")
        return "_".join(parts) if parts else "nominal"

    def slot_source(self, cam_key: str) -> str:
        """Key of the PHYSICAL camera whose image is fed into input slot `cam_key`."""
        pair = CAMERA_SLOT_SWAPS[self.camera_slots]
        if pair is None:
            return cam_key
        a, b = (_ROLE_KEY[r] for r in pair)
        return b if cam_key == a else a if cam_key == b else cam_key

    def apply_blackout(self, frame: np.ndarray, cam_key: str,
                       rng: np.random.Generator | None = None) -> np.ndarray:
        return apply_camera_blackout(frame, cam_key, self.blackout_mode,
                                     fill=self.blank_fill, rng=rng)

    def camera_is_absent(self, cam_key: str) -> bool:
        """Return True if this camera's tensor should be omitted entirely."""
        return is_camera_absent(cam_key, self.blackout_mode)

    def camera_is_zeroed(self, cam_key: str) -> bool:
        """True if this camera's pixels are replaced by a blank (render can be skipped)."""
        return is_camera_zeroed(cam_key, self.blackout_mode)

    def blank_for(self, shape, rng: np.random.Generator | None = None) -> np.ndarray:
        return blank_frame(shape, self.blank_fill, rng)

    def as_dict(self) -> dict:
        """Numeric/structured description, stored in run_summary.json for analysis."""
        return {
            "blackout_mode": self.blackout_mode,
            "position_target": self.position_target,
            "position_offset": list(self.position_offset),
            "tilt_target": self.tilt_target,
            "tilt_deg": self.tilt_deg,
            "blank_fill": self.blank_fill,
            "camera_slots": self.camera_slots,
        }

    def position_offset_for(self, role: str) -> Tuple[float, float, float]:
        """Return the position offset for the given camera role, or (0,0,0)."""
        if self.position_target == role:
            return self.position_offset
        return (0.0, 0.0, 0.0)

    
    def tilt_deg_for(self, role: str) -> float:
        """Return the tilt angle for the given camera role, or 0."""
        if self.tilt_target == role:
            return self.tilt_deg
        return 0.0


# Convenience instance: no camera perturbation applied
NOMINAL_PERTURBATION = CameraPerturbation()