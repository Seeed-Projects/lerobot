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

from .assets import MAX_GRASPABLE_M, ensure_so101_mjcf, write_if_changed
from .pieces import PIECES, PieceSpec, cube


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
    # "cube" or "duplo_2x2" -- see pieces.py.
    piece: str = "cube"
    block_size: float = DEFAULT_BLOCK_SIZE  # cube edge; ignored by fixed-size pieces
    # Colours to spawn, bottom of the finished stack first. None: the first `n_blocks`
    # of the piece's palette. Setting this overrides `n_blocks`.
    colors: tuple[str, ...] | None = None
    # "nearest": the block closest to the robot becomes the base, the rest follow by
    # distance. "listed": stack in the order given by `colors`.
    order: str = "nearest"
    # For interlocking pieces: "studded" models the hollow underside and studs, so a
    # brick seats over the one below; "solid" is a plain box with studs drawn on.
    collision: str = "studded"
    # Gear backlash in the arm joints (see assets.py). Off by default: the ideal arm.
    backlash: bool = False
    # Annulus (metres from the base) that blocks spawn in. Tuned to the reachable
    # top-down workspace measured by `workspace.py`.
    spawn_radius: tuple[float, float] = (0.17, 0.25)
    spawn_arc_deg: tuple[float, float] = (-55.0, 55.0)
    # Minimum centre-to-centre spacing at reset. Raised automatically for pieces that
    # need more room for the fingers (see `effective_min_separation`).
    min_separation: float = 0.050
    image_width: int = 320
    image_height: int = 240
    cameras: tuple[str, ...] = ("front", "wrist")
    timestep: float = 1.0 / 600.0  # 20 substeps at 30 Hz control

    def __post_init__(self):
        if self.piece not in PIECES:
            raise ValueError(f"unknown piece {self.piece!r}; choose from {sorted(PIECES)}")
        if self.order not in ("nearest", "listed"):
            raise ValueError("order must be 'nearest' or 'listed'")
        spec = self.spec
        if self.colors is not None:
            self.colors = tuple(self.colors)
            self.n_blocks = len(self.colors)
            for c in self.colors:
                spec.rgba(c)  # raises on an unknown colour
        if not 1 <= self.n_blocks <= len(spec.palette):
            raise ValueError(f"n_blocks must be between 1 and {len(spec.palette)}")
        if spec.width > MAX_GRASPABLE_M:
            raise ValueError(
                f"block_size={spec.width * 1000:.0f} mm exceeds the SO-101's measured grasp "
                f"limit of {MAX_GRASPABLE_M * 1000:.0f} mm. Run "
                "`python -m examples.so101_block_stacking.calibrate_gripper` to see the jaw curve."
            )

    @property
    def spec(self) -> PieceSpec:
        return cube(self.block_size) if self.piece == "cube" else PIECES[self.piece]()

    @property
    def block_colors(self) -> tuple[str, ...]:
        return self.colors if self.colors is not None else self.spec.colors[: self.n_blocks]

    @property
    def effective_min_separation(self) -> float:
        return max(self.min_separation, self.spec.min_separation)

    @property
    def task_description(self) -> str:
        """Natural-language instruction, stored with every recorded frame."""
        noun = "Duplo brick" if self.piece.startswith("duplo") else "block"
        names = self.block_colors
        if self.order == "listed" and len(names) == 2:
            return f"Put the {names[1]} {noun} on top of the {names[0]} {noun}."
        if self.order == "listed":
            return f"Stack the {noun}s from bottom to top: {', '.join(names)}."
        return f"Stack the {noun}s into a single tower."


# Named task presets for the CLIs (`--task`).
TASKS: dict[str, SceneConfig] = {
    "cubes": SceneConfig(),
    "duplo_yellow_on_blue": SceneConfig(piece="duplo_2x2", colors=("blue", "yellow"), order="listed"),
}


def build_scene_xml(cfg: SceneConfig) -> str:
    arm_xml = ensure_so101_mjcf(backlash=cfg.backlash)
    spec = cfg.spec
    meshdir = Path(arm_xml).parent / "assets"  # the arm's <compiler meshdir> applies here
    blocks = "".join(spec.body_xml(color, color, cfg.collision) for color in cfg.block_colors)
    # Press-fit tendons: one between every pair of bricks, anchored at their centres. The
    # env switches each one's dry friction on only while that pair is engaged.
    tendons = ""
    if cfg.collision == "snap" and getattr(spec, "fit_force", 0) > 0:
        names = cfg.block_colors
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
        tendons = (
            "<tendon>"
            + "".join(
                f'<spatial name="fit_{a}_{b}" frictionloss="0" width="0.0005" rgba="0 0 0 0" group="3" '
                # group 3 keeps it out of camera images (a zero-alpha tendon is still drawn).
                # Near-hard dry friction. With the solver defaults the friction constraint is
                # soft enough to act like a damper: a brick set on the studs slid home under
                # its own weight at ~10 mm/s. At this impedance creep is ~0.003 mm/s.
                f'solreffriction="0.001 1" solimpfriction="0.9999 0.9999 0.001 0.5 2">'
                f'<site site="{a}_c"/><site site="{b}_c"/></spatial>'
                for a, b in pairs
            )
            + "</tendon>"
        )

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
        {spec.asset_xml(meshdir)}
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
              material="table" condim="4" friction="1.0 0.02 0.0002"
              solimp="0.99 0.999 0.0005" solref="0.004 1"/>

        <!-- Fixed scene cameras, all aimed at the workspace centre. `wrist` is
             defined inside the arm model. -->
        <camera name="front" pos="0.62 0.00 0.30" xyaxes="{look_at((0.62, 0.0, 0.30), WORKSPACE_CENTER)}" fovy="58"/>
        <camera name="side" pos="0.24 -0.48 0.28" xyaxes="{look_at((0.24, -0.48, 0.28), WORKSPACE_CENTER)}" fovy="55"/>
        <camera name="top" pos="0.22 0 0.62" xyaxes="{look_at((0.22, 0.0, 0.62), WORKSPACE_CENTER)}" fovy="55"/>
{blocks}
    </worldbody>
    {tendons}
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
    write_if_changed(dst, xml)
    return dst
