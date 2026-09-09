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

"""Builds the SO-101 block-stacking scene as an MJCF string."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .assets import MAX_GRASPABLE_M, ensure_so101_mjcf


def look_at(eye, target, world_up=(0.0, 0.0, 1.0)) -> str:
    """MJCF `xyaxes` for a camera at `eye` looking at `target`.

    Hand-writing `xyaxes` is a reliable way to get a camera pointing backwards --
    MuJoCo views along the camera's -z, so the sign convention is easy to invert.
    """
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = eye - target  # camera +z points away from the target
    z /= np.linalg.norm(z)
    up = np.asarray(world_up, float)
    x = np.cross(up, z)  # image right
    if np.linalg.norm(x) < 1e-6:  # looking straight down: pick any consistent right
        x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)  # image up
    return " ".join(f"{v:.5f}" for v in (*x, *y))


# Distinct in both RGB and greyscale, so a policy cannot cheat on brightness alone.
BLOCK_COLORS = (
    ("red", "0.86 0.20 0.18 1"),
    ("blue", "0.20 0.40 0.86 1"),
    ("green", "0.25 0.70 0.30 1"),
    ("yellow", "0.95 0.80 0.15 1"),
)

# The gripper can pinch up to ~40 mm (assets.MAX_GRASPABLE_M). 20 mm is chosen well
# inside that, for two reasons that have nothing to do with the jaws: a smaller cube
# leaves more of the arm's cramped vertical workspace for stacking, and a 3-4 block
# tower of 20 mm cubes stays inside the reachable height. Up to ~30 mm works if you
# reduce n_blocks; see README "Sizing".
DEFAULT_BLOCK_SIZE = 0.020

# Roughly the middle of the reachable top-down workspace; cameras aim here.
WORKSPACE_CENTER = (0.22, 0.0, 0.04)


@dataclass
class SceneConfig:
    n_blocks: int = 3
    block_size: float = DEFAULT_BLOCK_SIZE
    block_mass: float = 0.02
    # Annulus (metres from the base) that blocks spawn in. Tuned to the reachable
    # top-down workspace measured by `workspace.py`.
    spawn_radius: tuple[float, float] = (0.17, 0.25)
    spawn_arc_deg: tuple[float, float] = (-55.0, 55.0)
    # Minimum centre-to-centre spacing at reset, so blocks start clearly separated.
    min_separation: float = 0.050
    image_width: int = 320
    image_height: int = 240
    cameras: tuple[str, ...] = ("front", "wrist")
    timestep: float = 1.0 / 600.0  # 20 substeps at 30 Hz control

    def __post_init__(self):
        if self.n_blocks > len(BLOCK_COLORS):
            raise ValueError(f"n_blocks must be <= {len(BLOCK_COLORS)}")
        if self.block_size > MAX_GRASPABLE_M:
            raise ValueError(
                f"block_size={self.block_size * 1000:.0f} mm exceeds the SO-101's measured grasp "
                f"limit of {MAX_GRASPABLE_M * 1000:.0f} mm. Run "
                "`python -m examples.so101_block_stacking.calibrate_gripper` to see the jaw curve."
            )


def build_scene_xml(cfg: SceneConfig) -> str:
    arm_xml = ensure_so101_mjcf()
    half = cfg.block_size / 2.0

    blocks = []
    for i in range(cfg.n_blocks):
        name, rgba = BLOCK_COLORS[i]
        # Spawned at a placeholder pose; the env randomises these on reset().
        blocks.append(f"""
        <body name="block_{name}" pos="{0.20 + 0.06 * i:.3f} 0 {half:.4f}">
            <freejoint name="block_{name}_free"/>
            <inertial pos="0 0 0" mass="{cfg.block_mass}"
                      diaginertia="{(cfg.block_mass * (2 * half) ** 2 / 6):.3e} {(cfg.block_mass * (2 * half) ** 2 / 6):.3e} {(cfg.block_mass * (2 * half) ** 2 / 6):.3e}"/>
            <geom name="block_{name}_geom" type="box" size="{half:.4f} {half:.4f} {half:.4f}"
                  rgba="{rgba}" condim="4" friction="1.0 0.02 0.0002"
                  solimp="0.95 0.99 0.001" solref="0.005 1"/>
        </body>""")

    return f"""<mujoco model="so101_block_stacking_scene">
    <include file="{Path(arm_xml).name}"/>

    <option timestep="{cfg.timestep}" integrator="implicitfast" cone="elliptic" impratio="10"/>
    <!-- elliptic cone + impratio=10 give a much less slippery friction cone than the
         default pyramidal one; without this a grasped block creeps out of the jaws. -->

    <visual>
        <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
        <rgba haze="0.15 0.25 0.35 1"/>
        <global azimuth="150" elevation="-25" offwidth="1280" offheight="960"/>
        <quality shadowsize="4096"/>
    </visual>

    <asset>
        <texture type="skybox" builtin="gradient" rgb1="0.35 0.45 0.58" rgb2="0.08 0.10 0.14"
                 width="512" height="3072"/>
        <texture type="2d" name="tabletex" builtin="checker" mark="edge"
                 rgb1="0.62 0.60 0.56" rgb2="0.54 0.52 0.48" markrgb="0.75 0.74 0.71"
                 width="512" height="512"/>
        <material name="table" texture="tabletex" texuniform="true" texrepeat="6 6"
                  reflectance="0.05" specular="0.2" shininess="0.3"/>
    </asset>

    <worldbody>
        <light pos="0.25 0.25 0.9" dir="-0.2 -0.2 -1" directional="true" diffuse="0.5 0.5 0.5"/>
        <!-- Second light casts no shadow: two shadow-casting lights over an extended
             plane produce a speckled aliasing band that lands in the camera images. -->
        <light pos="0.2 -0.4 0.8" dir="0 0.4 -1" directional="false"
               diffuse="0.35 0.35 0.35" castshadow="false"/>

        <!-- Kept small on purpose: the shadow map is fitted to the scene extents, so a
             large table wastes resolution and aliases visibly in the observations. -->
        <geom name="table" type="plane" size="0.55 0.55 0.02" pos="0.12 0 0"
              material="table" condim="4" friction="1.0 0.02 0.0002"/>

        <!-- Fixed scene cameras, all aimed at the workspace centre. `wrist` is
             defined inside the arm model. -->
        <camera name="front" pos="0.62 0.00 0.30" xyaxes="{look_at((0.62, 0.0, 0.30), WORKSPACE_CENTER)}" fovy="58"/>
        <camera name="side" pos="0.24 -0.48 0.28" xyaxes="{look_at((0.24, -0.48, 0.28), WORKSPACE_CENTER)}" fovy="55"/>
        <camera name="top" pos="0.22 0 0.62" xyaxes="{look_at((0.22, 0.0, 0.62), WORKSPACE_CENTER)}" fovy="55"/>
{"".join(blocks)}
    </worldbody>
</mujoco>
"""


def write_scene(cfg: SceneConfig, path: Path | None = None) -> Path:
    """Write the scene next to the cached arm XML so the <include> and meshdir resolve.

    The filename carries a hash of the generated MJCF. Two `SceneConfig`s that differ
    (a 20 mm and a 25 mm scene, say) must not share a path: they would overwrite each
    other, and whichever env loaded second would silently get the other's geometry.
    Identical configs deliberately do share a file, so vectorised envs reuse one.
    """
    arm_xml = ensure_so101_mjcf()
    xml = build_scene_xml(cfg)
    if path is not None:
        dst = Path(path)
    else:
        digest = hashlib.sha1(xml.encode(), usedforsecurity=False).hexdigest()[:12]
        dst = arm_xml.parent / f"scene_block_stacking_{digest}.xml"
    if not dst.exists() or dst.read_text() != xml:
        dst.write_text(xml)
    return dst
