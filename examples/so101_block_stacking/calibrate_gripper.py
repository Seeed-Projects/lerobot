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

"""Measure the SO-101 gripper and re-derive the collision-pad constants.

Run this after bumping `SO_ARM100_SHA`, or when changing the pad geometry:

    python -m examples.so101_block_stacking.calibrate_gripper

Why this script exists: the SO-101 gripper is **not** a parallel jaw. The moving jaw
is a finger on a hinge ~58 mm from the pad, so as it opens the pad swings both outward
*and* along the approach axis. Two consequences drive the whole design:

1. The pads only line up at one opening angle, so the pads (and the grasp site) must be
   placed for the angle you actually grasp at -- picked here as `DESIGN_GAP_M`.
2. The distance from the grasp site down to the lowest pad point is not a fixed property
   of the fingers; it changes with the opening angle. The expert needs it to keep the
   fingertips off the table, so it is reported here rather than guessed.

The numbers this prints are pasted back into `assets.py`.
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np

# The gap we design the pads around: a 20 mm block with a couple of mm of squeeze.
DESIGN_GAP_M = 0.018

# Where to measure. Must be a genuinely fingers-down pose, which is why it is solved by
# IK rather than written out as joint angles: a hand-picked "looks about right" joint
# vector was 32.7 deg off vertical here, and since every number this script reports is a
# *vertical* offset, that tilt silently corrupted all of them -- including the fingertip
# clearance the expert uses to avoid the table.
MEASURE_AT = (0.20, 0.0, 0.06)


def _set_pose(model, data, gripper_angle: float, q_arm) -> None:
    for i, name in enumerate(("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")):
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]] = q_arm[i]
    data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gripper")]] = (
        gripper_angle
    )
    mujoco.mj_forward(model, data)


def _z_range(model, data, gid: int) -> tuple[float, float]:
    """World z extent of a box geom."""
    rot = data.geom_xmat[gid].reshape(3, 3)
    c = data.geom_xpos[gid]
    s = model.geom_size[gid]
    corners = np.array(
        [[sx * s[0], sy * s[1], sz * s[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    )
    return tuple(np.percentile((corners @ rot.T + c)[:, 2], [0, 100]))


def measure(model_path) -> dict:
    from .kinematics import SO101Kinematics, yaw_axis

    m = mujoco.MjModel.from_xml_path(str(model_path))
    d = mujoco.MjData(m)
    ik = SO101Kinematics(m)
    res = ik.solve(MEASURE_AT, jaw_axis=yaw_axis(0.0))
    if not res.ok:
        raise RuntimeError(f"could not reach the measurement pose {MEASURE_AT}")
    q_arm = res.qpos
    tilt = float(np.degrees(np.arccos(np.clip(-ik.approach_axis(q_arm)[2], -1.0, 1.0))))
    if tilt > 1.0:
        raise RuntimeError(f"measurement pose is {tilt:.1f} deg off vertical; measurements would be skewed")
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_center")
    gf = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "fixed_pad")
    gm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "moving_pad")

    rows = []
    ft = np.zeros(6)
    for deg in np.arange(-10, 101, 1.0):
        _set_pose(m, d, np.radians(deg), q_arm)
        site_z = float(d.site_xpos[sid][2])
        gap = float(mujoco.mj_geomDistance(m, d, gf, gm, 0.5, ft))
        flo, fhi = _z_range(m, d, gf)
        mlo, mhi = _z_range(m, d, gm)
        lo, hi = max(flo, mlo), min(fhi, mhi)
        rows.append(
            {
                "deg": float(deg),
                "gap": gap,
                "overlap": hi - lo,
                # Where the usable pinch band sits, measured *below* the grasp site.
                "band_top_below_site": site_z - hi,
                "band_bot_below_site": site_z - lo,
                "band_mid_below_site": site_z - 0.5 * (lo + hi),
                "tip_below_site": site_z - min(flo, mlo),
            }
        )
    return {"rows": rows, "tilt_deg": tilt}


def report(model_path, design_gap: float = DESIGN_GAP_M) -> dict:
    data = measure(model_path)
    rows = data["rows"]
    gaps = np.array([r["gap"] for r in rows])
    degs = np.array([r["deg"] for r in rows])

    print(
        f"{'grip_deg':>9} {'gap_mm':>8} {'overlap_mm':>11} {'band_mid_below_site_mm':>23} {'tip_below_site_mm':>19}"
    )
    for r in rows:
        if int(r["deg"]) % 10:
            continue
        print(
            f"{r['deg']:9.0f} {r['gap'] * 1000:8.1f} {r['overlap'] * 1000:11.1f}"
            f" {r['band_mid_below_site'] * 1000:23.1f} {r['tip_below_site'] * 1000:19.1f}"
        )

    # Largest block the pads can actually pinch, over the whole range.
    usable = [r for r in rows if r["overlap"] > 0]
    best = max(usable, key=lambda r: min(r["gap"], r["overlap"]))
    print(
        f"\nmax graspable block ~= {min(best['gap'], best['overlap']) * 1000:.1f} mm"
        f"  (at {best['deg']:.0f} deg: gap {best['gap'] * 1000:.1f} mm, overlap {best['overlap'] * 1000:.1f} mm)"
    )

    i = int(np.argmin(np.abs(gaps - design_gap)))
    r = rows[i]
    print(
        f"\nAt the design gap ({design_gap * 1000:.0f} mm -> {r['deg']:.0f} deg):\n"
        f"  pinch band spans {r['band_top_below_site'] * 1000:.1f}..{r['band_bot_below_site'] * 1000:.1f} mm below the grasp site\n"
        f"  band centre is    {r['band_mid_below_site'] * 1000:+.1f} mm below the grasp site  <- shift GRASP_SITE_POS z by this\n"
        f"  vertical overlap  {r['overlap'] * 1000:.1f} mm\n"
        f"  lowest pad point  {r['tip_below_site'] * 1000:.1f} mm below the grasp site  <- min grasp height above the table"
    )
    print("\nGRIPPER_ANGLE_TO_GAP_M sample points (radians -> metres):")
    for deg in (-10, 0, 10, 20, 30, 40, 55, 70, 85, 100):
        j = int(np.argmin(np.abs(degs - deg)))
        print(f"    {np.radians(rows[j]['deg']):+.4f}: {rows[j]['gap']:.4f},   # {deg:+d} deg")
    return {"design": r, "best": best, "rows": rows}


if __name__ == "__main__":
    from .assets import ensure_so101_mjcf

    ap = argparse.ArgumentParser()
    ap.add_argument("--design-gap", type=float, default=DESIGN_GAP_M)
    args = ap.parse_args()
    report(ensure_so101_mjcf(), args.design_gap)
