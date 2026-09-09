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

"""Print the SO-101's reachable workspace *for a top-down grasp*.

    python -m examples.so101_block_stacking.workspace

Run this before changing `ExpertConfig.transit_height`, `stack_clearance`, or
`SceneConfig.spawn_radius`. The arm's raw reach is ~0.35 m, but holding the gripper
vertical costs two of its five joints, and the envelope that remains is much smaller --
it tops out near z = 0.09 m. Waypoints outside it do not raise an error: the IK simply
returns its closest non-converged guess, the arm goes somewhere slightly wrong, and a
carried block gets dragged off course. Every early failure in this example traced back
to a height that looked reasonable and was quietly unreachable.
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np

from .kinematics import SO101Kinematics, yaw_axis
from .scene import SceneConfig, write_scene

TOL_OK = 0.0015  # 1.5 mm: good enough to grasp a 20 mm block
TOL_MARGINAL = 0.006


def scan(ik: SO101Kinematics, radii, heights, angles_deg, yaws_deg) -> np.ndarray:
    """Worst-case IK position error (metres) over the given yaw/azimuth samples."""
    worst = np.zeros((len(radii), len(heights)))
    for i, r in enumerate(radii):
        for j, z in enumerate(heights):
            e = 0.0
            for th in angles_deg:
                for psi in yaws_deg:
                    t = np.array([r * np.cos(np.radians(th)), r * np.sin(np.radians(th)), z])
                    e = max(e, ik.solve(t, jaw_axis=yaw_axis(np.radians(psi))).pos_err)
            worst[i, j] = e
    return worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--z-max", type=float, default=0.16)
    ap.add_argument("--r-max", type=float, default=0.32)
    args = ap.parse_args(argv)

    cfg = SceneConfig()
    model = mujoco.MjModel.from_xml_path(str(write_scene(cfg)))
    ik = SO101Kinematics(model)

    radii = np.arange(0.10, args.r_max + 1e-9, 0.02)
    heights = np.arange(0.02, args.z_max + 1e-9, 0.01)
    worst = scan(ik, radii, heights, angles_deg=(-55, -25, 0, 25, 55), yaws_deg=(0, 45, 90))

    print("Top-down reachability: worst-case IK error over azimuth +-55 deg and jaw yaw 0/45/90 deg.")
    print("  '#' <= 1.5mm (graspable)   '+' <= 6mm (marginal)   '.' unreachable\n")
    print("   z(cm) " + "".join(f"{z * 100:4.0f}" for z in heights))
    for i, r in enumerate(radii):
        row = "".join(
            "   #" if worst[i, j] <= TOL_OK else ("   +" if worst[i, j] <= TOL_MARGINAL else "   .")
            for j in range(len(heights))
        )
        print(f"  r={r:.2f} {row}")

    good = worst <= TOL_OK
    zs = [heights[j] for j in range(len(heights)) if good[:, j].any()]
    rs = [radii[i] for i in range(len(radii)) if good[i, :].any()]
    print(f"\ngraspable heights: {min(zs) * 100:.0f}..{max(zs) * 100:.0f} cm")
    print(f"graspable radii:   {min(rs) * 100:.0f}..{max(rs) * 100:.0f} cm")

    # The band usable at *every* height we care about is what the spawn area must fit in.
    band = [radii[i] for i in range(len(radii)) if good[i, heights <= 0.09].all()]
    if band:
        print(f"radii reachable at all heights <= 9 cm: {min(band) * 100:.0f}..{max(band) * 100:.0f} cm")
    print(f"\ncurrent SceneConfig.spawn_radius = {cfg.spawn_radius}  (metres)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
