#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fetch and patch the upstream SO-101 MuJoCo description.

The SO-101 MJCF lives in `TheRobotStudio/SO-ARM100`, not in LeRobot, and its meshes
total ~16 MB -- too large to vendor. We download them once into the LeRobot cache
(same approach as `examples/isaac_teleop_to_so101/common.py` takes for the URDF) and
pin to a commit SHA so the physics does not silently change under you.

The upstream model is built for visualization and IK, not for grasping. Two patches
are applied on top of it (see `patch_arm_mjcf`):

1. **Jaw collision geometry.** Both jaws collide as *convex meshes*, and MuJoCo
   collides meshes by their convex hull. The hull of the fixed jaw and the hull of
   the moving jaw overlap by 13.6 mm at *every* gripper angle, which means the space
   between the fingers is solid as far as the collision engine is concerned -- no
   object can ever enter the grasp. We drop the two jaw meshes from the collision
   set (keeping them as visuals) and replace them with explicit box pads on the
   actual finger faces.

2. **A wrist camera.** The upstream `_camera` variant models the mount and the module
   body but declares no `<camera>`, so it renders nothing. We add one at the module.
"""

from __future__ import annotations

import logging
import os
import shutil
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from lerobot.utils.constants import HF_LEROBOT_HOME

logger = logging.getLogger(__name__)

# Pinned so the fetched physics is reproducible. Bump deliberately, then re-verify
# the jaw geometry with `python -m examples.so101_block_stacking.calibrate_gripper`.
SO_ARM100_SHA = "eecbe3e0a9ebb23e25ad7b2759b03884c6660903"
_RAW_BASE = f"https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/{SO_ARM100_SHA}/Simulation/SO101"

# The camera variant carries the wrist-camera mount, matching the common real SO-101 build.
ARM_XML = "so101_new_calib_camera.xml"

MESHES = (
    "base_motor_holder_so101_v1.stl",
    "base_so101_v2.stl",
    "motor_holder_so101_base_v1.stl",
    "motor_holder_so101_wrist_v1.stl",
    "moving_jaw_so101_v1.stl",
    "rotation_pitch_so101_v1.stl",
    "sts3215_03a_no_horn_v1.stl",
    "sts3215_03a_v1.stl",
    "under_arm_so101_v1.stl",
    "upper_arm_so101_v1.stl",
    "waveshare_mounting_plate_so101_v2.stl",
    "wrist_camera_mount_so101_v1.stl",
    "wrist_camera_so101_v1.stl",
    "wrist_roll_follower_so101_v1.stl",
    "wrist_roll_pitch_so101_v2.stl",
)

CACHE_DIR = HF_LEROBOT_HOME / "robot-mjcf" / f"so101-{SO_ARM100_SHA[:8]}"

# ---------------------------------------------------------------------------
# Gripper geometry, measured from the upstream meshes (see calibrate_gripper.py).
# All values are in metres, in the frame named by the comment.
# ---------------------------------------------------------------------------

# Fixed jaw, in the `gripper` body frame. The finger runs along -z; its inner face
# (pointing +x, toward the moving jaw) sits at x = -0.0079.
#
# Spans the finger's usable length: mesh z from -0.1025 to -0.0485.
FIXED_PAD_POS = (-0.0115, 0.0, -0.0755)
FIXED_PAD_HALF = (0.0036, 0.0075, 0.0270)

# Moving jaw, in the `moving_jaw_so101_v1` body frame. The finger runs along -y; its
# inner face (pointing -x) sits at x = -0.0123.
MOVING_PAD_POS = (-0.0087, -0.0550, 0.0190)
MOVING_PAD_HALF = (0.0036, 0.0250, 0.0080)

# The point IK drives: the centre of the pinch band at the design opening angle.
# Derived by `calibrate_gripper.py` -- do not hand-tune. The band is *not* centred on
# the fingertips, because the moving jaw is a hinged finger whose pad swings along the
# approach axis as it opens, so the band centre depends on the opening angle.
GRASP_SITE_POS = (0.0, 0.0, -0.0781)

# Distance from the grasp site down to the lowest point of either pad, MEASURED by
# calibrate_gripper.py. The grasp site must stay at least this far above the table or the
# fingers drive into it, the IK stops converging, and the descent stalls with the block
# badly offset in the jaws.
#
# Do not derive this by arithmetic from a site shift -- moving the site *up* the approach
# axis increases this distance, and getting that sign backwards produced a 13 mm error
# that had the arm quietly pressing its fingertips through the table on every grasp,
# while still appearing to succeed.
PAD_TIP_BELOW_SITE = 0.0260

# Jaw gap as a function of the `gripper` joint angle, measured off the pads over the
# joint's full range. It has to span the whole range: `gripper_angle_for_gap` interpolates
# and CLAMPS, so a table that stops early silently caps how wide the jaws will ever open.
GRIPPER_ANGLE_TO_GAP_M = {
    -0.1745: 0.0021,  # -10 deg, fully closed
    0.0000: 0.0158,
    0.1745: 0.0212,  # 10 deg
    0.3491: 0.0268,  # 20 deg
    0.5236: 0.0324,  # 30 deg
    0.6981: 0.0380,  # 40 deg
    0.9599: 0.0456,  # 55 deg
    1.2217: 0.0522,  # 70 deg
    1.4835: 0.0578,  # 85 deg
    1.7453: 0.0625,  # 100 deg, joint limit
}

# The largest cube the gripper can pinch, where jaw gap and the pads' vertical overlap
# cross: 45 deg, 40.6 mm gap against 40.2 mm of overlap. Measured with the gripper truly
# vertical -- an earlier measurement taken in a pose 33 deg off vertical reported the
# overlap collapsing at 40 deg and put this figure at 25 mm, which was pure artifact.
MAX_GRASPABLE_M = 0.040

# Only the moving jaw moves, so the *centre* of the opening is not fixed: it sits on the
# grasp site only at this one gap, and drifts toward the moving jaw as the jaws open.
# Ignoring this is subtly fatal -- approaching a block with the jaws wide puts the block
# a couple of mm inside the fixed pad, so the descent collides with its own finger.
GAP_AT_NEUTRAL_M = 0.0158


def jaw_center_offset(gap_m: float) -> float:
    """Offset of the jaw-opening centre from the grasp site, along the gripper's +x.

    Add `offset * jaw_axis` to the grasp site to get the point midway between the pads;
    subtract it from a desired block position to get where to drive the site.
    """
    return 0.5 * (gap_m - GAP_AT_NEUTRAL_M)


# Gear backlash per arm joint, from the upstream model's (unused) `backlash` class.
BACKLASH_RAD = 0.008726646259971648  # 0.5 deg
BACKLASH_JOINTS = (
    ("shoulder", "shoulder_pan"),
    ("upper_arm", "shoulder_lift"),
    ("lower_arm", "elbow_flex"),
    ("wrist", "wrist_flex"),
    ("gripper", "wrist_roll"),
)


def write_if_changed(dst: Path, text: str) -> None:
    """Atomically replace `dst` with `text`, unless it already holds exactly that.

    Several processes build these files at once -- every worker of an AsyncVectorEnv,
    parallel eval jobs -- and each loads what the others write. A plain overwrite lets
    one of them read a half-written model. Writing to a private temp file and renaming
    it over the target is atomic: readers see the old file or the new one, never a torn
    one.
    """
    try:
        if dst.read_text() == text:
            return
    except FileNotFoundError:
        pass
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, dst)


def _download(name: str, dest: Path) -> None:
    if dest.exists():
        return
    url = f"{_RAW_BASE}/{name}"
    # Per-process temp name: two processes fetching the same file must not share one.
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    with urlopen(url, timeout=60) as resp, tmp.open("wb") as fh:  # noqa: S310 - pinned https URL
        shutil.copyfileobj(resp, fh)
    tmp.replace(dest)


def fetch_so101_assets(cache_dir: Path | None = None) -> Path:
    """Download the pinned SO-101 MJCF + meshes into the cache. Returns the model dir."""
    root = Path(cache_dir) if cache_dir else CACHE_DIR
    meshdir = root / "assets"
    meshdir.mkdir(parents=True, exist_ok=True)

    todo = [(ARM_XML, root / ARM_XML)] + [(f"assets/{m}", meshdir / m) for m in MESHES]
    todo = [(n, p) for n, p in todo if not p.exists()]
    if todo:
        logger.info("Fetching SO-101 description (%d files) into %s", len(todo), root)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda item: _download(*item), todo))
    return root


def _box(name: str, pos, half, rgba) -> ET.Element:
    """A friction pad. condim=4 adds torsional friction so a grasped block cannot spin."""
    return ET.Element(
        "geom",
        {
            "name": name,
            "type": "box",
            "group": "3",
            "pos": " ".join(f"{v:.6g}" for v in pos),
            "size": " ".join(f"{v:.6g}" for v in half),
            "rgba": rgba,
            "condim": "4",
            "friction": "1.6 0.05 0.0005",
            # Hard, like the blocks: a softer pad let the fingertips sink ~0.7 mm into a
            # brick's studs while pressing it home.
            "solimp": "0.99 0.999 0.0005",
            "solref": "0.004 1",
            "priority": "2",  # pad friction (and stiffness) win over the block's
        },
    )


def patch_arm_mjcf(src: Path, dst: Path, backlash: bool = False) -> Path:
    """Apply the grasping + camera patches to the upstream arm MJCF."""
    tree = ET.parse(src)
    root = tree.getroot()
    root.set("model", "so101_block_stacking")

    bodies = {b.get("name"): b for b in root.iter("body")}
    gripper, jaw = bodies["gripper"], bodies["moving_jaw_so101_v1"]

    # --- Patch 1: usable jaw collision geometry -----------------------------
    # Demote the two jaw collision meshes to visual-only. They are identified by
    # mesh name; the visual twin (class="visual") is left untouched.
    demoted = 0
    for body, mesh_name in ((gripper, "wrist_roll_follower_so101_v1"), (jaw, "moving_jaw_so101_v1")):
        for geom in body.findall("geom"):
            if geom.get("mesh") == mesh_name and geom.get("class") == "collision":
                body.remove(geom)
                demoted += 1
    if demoted != 2:
        raise RuntimeError(
            f"Expected to demote 2 jaw collision meshes, found {demoted}. "
            "The upstream MJCF changed -- re-check SO_ARM100_SHA and the jaw geometry."
        )

    gripper.append(_box("fixed_pad", FIXED_PAD_POS, FIXED_PAD_HALF, "0.15 0.15 0.15 1"))
    jaw.append(_box("moving_pad", MOVING_PAD_POS, MOVING_PAD_HALF, "0.15 0.15 0.15 1"))
    gripper.append(
        ET.Element(
            "site",
            {
                "name": "grasp_center",
                "pos": " ".join(f"{v:.6g}" for v in GRASP_SITE_POS),
                "size": "0.004",
                "rgba": "1 0 0 0.6",
                "group": "4",
            },
        )
    )

    # --- Patch 2: an actual wrist camera ------------------------------------
    # The module body's +z points at the grasp centre (verified: dot=0.97), and MuJoCo
    # cameras look down their own -z, so quat 0 1 0 0 (180 deg about x) aims the lens
    # correctly. The module mesh occupies z up to +0.0263, so the camera must sit just
    # beyond that front face -- at the body origin it renders the inside of its own shell.
    cam_body = bodies["wrist_camera"]
    cam_body.append(
        ET.Element(
            "camera",
            {
                "name": "wrist",
                "pos": "0 0 0.028",
                "quat": "0 1 0 0",
                "fovy": "58",
                "mode": "fixed",
            },
        )
    )

    # --- Optional patch 3: gear backlash --------------------------------------
    # The upstream model defines a `backlash` joint class (+-0.5 deg of free play, the
    # STS3215's gear lash) but never uses it. With `backlash`, each arm joint gets an
    # unactuated hinge in series with it, free within that range. The servo's encoder
    # reads the motor side, so this play is invisible to the joint readings -- which is
    # exactly why it matters: the arm is not quite where its sensors say.
    if backlash:
        for body_name, joint_name in BACKLASH_JOINTS:
            body = bodies[body_name]
            main = next(j for j in body.findall("joint") if j.get("name") == joint_name)
            at = list(body).index(main) + 1
            body.insert(
                at,
                ET.Element(
                    "joint",
                    {
                        "name": f"{joint_name}_backlash",
                        "type": "hinge",
                        "axis": main.get("axis", "0 0 1"),
                        "limited": "true",
                        "range": f"{-BACKLASH_RAD:.6g} {BACKLASH_RAD:.6g}",
                        "damping": "0.01",
                        "frictionloss": "0",
                        "armature": "0.01",
                        # Gear lash ends at a hard stop. MuJoCo joint limits are soft by
                        # default, and with the default stiffness the play ran to ~1 deg
                        # under load -- double the modelled lash.
                        "solreflimit": "0.001 1",
                    },
                ),
            )

    dst.parent.mkdir(parents=True, exist_ok=True)
    write_if_changed(dst, ET.tostring(root, encoding="unicode"))
    return dst


def ensure_so101_mjcf(cache_dir: Path | None = None, backlash: bool = False) -> Path:
    """Fetch (once) and patch the SO-101 arm MJCF. Returns the patched XML path.

    The download is cached; the *patch* is always re-applied. Patching is a sub-millisecond
    XML rewrite, and caching it means every edit to the pad constants or the wrist camera
    silently has no effect until someone clears the cache by hand -- which cost real
    debugging time while this example was being written.
    """
    root = fetch_so101_assets(cache_dir)
    name = "so101_patched_backlash.xml" if backlash else "so101_patched.xml"
    return patch_arm_mjcf(root / ARM_XML, root / name, backlash=backlash)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(ensure_so101_mjcf())
