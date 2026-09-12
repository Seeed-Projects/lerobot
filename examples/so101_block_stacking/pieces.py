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

"""The things that get stacked: plain cubes, and a Duplo 2x2 brick.

A piece supplies its MJCF body, the dimensions the expert needs to grasp and place it,
and the tolerances that decide whether a stack counts.

The Duplo brick is LDraw part 3437 (library.ldraw.org/parts/6083). Every dimension
below is read off the official part file and its primitives, in LDraw units
(1 LDU = 0.4 mm):

    body          80 x 80 x 48 LDU   32.0 x 32.0 x 19.2 mm
    walls, top    4 LDU              1.6 mm
    studs         4x, at +-20 LDU    at +-8.0 mm, radius 4.8 mm, height 4.4 mm (hollow)
    centre tube   radius 16 LDU      6.4 mm, hangs from the top to 1.6 mm above the bottom
    wall ribs     8x, 2 LDU deep     0.8 mm, one on each wall beside each stud

The brick is *hollow* underneath, and that is the whole point of modelling it properly:
stacking a Duplo brick means lowering its cavity over the studs of the one below until
the two bodies meet, at which point the studs lock it in place. A solid box would sit
on top of the studs instead, 4.4 mm too high and free to slide off.

Collision is built from primitives, not the mesh, because MuJoCo collides a mesh as its
convex hull -- which would fill the cavity and turn the brick back into a solid block.
The rendered mesh is the real LDraw geometry (see `ldraw.py`); the collision shapes are
grouped so they never appear in camera images.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

LDU = 0.0004


def _f(*vals: float) -> str:
    return " ".join(f"{v:.6g}" for v in vals)


@dataclass(frozen=True)
class PieceSpec:
    """Geometry + task tolerances for one kind of stackable piece."""

    name: str
    width: float  # square footprint edge: the face-to-face span the jaws close on
    height: float  # body height, excluding studs -- this is the stacking pitch
    mass: float
    # A placed piece counts as stacked when within these of its slot. For interlocking
    # pieces these must be tighter than the stud height, or a brick resting *on top of*
    # the studs instead of seated over them would be scored a success.
    xy_tol: float
    z_tol: float
    yaw_tol: float | None  # None: yaw irrelevant (a cube is a cube at any angle)
    # Whether the expert rotates the carried piece to match the one below. Required for
    # interlocking pieces; a cube can go down at any yaw.
    align_yaw: bool
    min_separation: float  # spawn spacing, centre to centre
    palette: tuple[tuple[str, str], ...]
    ldraw_part: str | None = None
    stud_height: float = 0.0  # height of anything protruding above the body (Duplo studs)

    def rgba(self, color: str) -> str:
        for name, rgba in self.palette:
            if name == color:
                return rgba
        raise ValueError(f"{self.name} has no colour {color!r}; choose from {[n for n, _ in self.palette]}")

    @property
    def colors(self) -> tuple[str, ...]:
        return tuple(n for n, _ in self.palette)

    # -- MJCF --------------------------------------------------------------
    def asset_xml(self, meshdir: Path) -> str:
        return ""

    def body_xml(self, name: str, color: str, collision: str) -> str:
        raise NotImplementedError

    def _inertial(self) -> str:
        w, h, m = self.width, self.height, self.mass
        ixx = m * (w * w + h * h) / 12.0
        izz = m * (w * w + w * w) / 12.0
        return f'<inertial pos="0 0 0" mass="{m:.6g}" diaginertia="{_f(ixx, ixx, izz)}"/>'


# Distinct in both RGB and greyscale, so a policy cannot cheat on brightness alone.
CUBE_PALETTE = (
    ("red", "0.86 0.20 0.18 1"),
    ("blue", "0.20 0.40 0.86 1"),
    ("green", "0.25 0.70 0.30 1"),
    ("yellow", "0.95 0.80 0.15 1"),
)

# LDraw's official colour values: 1 Blue #0055BF, 14 Yellow #F2CD37, 4 Red #C91A09,
# 2 Green #237841.
DUPLO_PALETTE = (
    ("blue", "0.000 0.333 0.749 1"),
    ("yellow", "0.949 0.804 0.216 1"),
    ("red", "0.788 0.102 0.035 1"),
    ("green", "0.137 0.471 0.255 1"),
)


@dataclass(frozen=True)
class CubeSpec(PieceSpec):
    def body_xml(self, name: str, color: str, collision: str) -> str:
        del collision  # a cube has only one collision model
        half = self.width / 2.0
        return f"""
        <body name="block_{name}" pos="0 0 {half:.4f}">
            <freejoint name="block_{name}_free"/>
            {self._inertial()}
            <geom name="block_{name}_geom" type="box" size="{_f(half, half, half)}"
                  rgba="{self.rgba(color)}" condim="4" friction="1.0 0.02 0.0002"
                  solimp="0.99 0.999 0.0005" solref="0.005 1"/>
        </body>"""


def cube(size: float = 0.020) -> CubeSpec:
    return CubeSpec(
        name="cube",
        width=size,
        height=size,
        mass=0.02,
        xy_tol=0.009,
        z_tol=0.006,
        yaw_tol=None,
        align_yaw=False,
        min_separation=0.050,
        palette=CUBE_PALETTE,
    )


# --- Duplo 2x2 ----------------------------------------------------------------
DUPLO_W = 80 * LDU  # 32.0 mm
DUPLO_H = 48 * LDU  # 19.2 mm
DUPLO_WALL = 4 * LDU  # 1.6 mm
DUPLO_STUD_R = 12 * LDU  # 4.8 mm
DUPLO_STUD_H = 11 * LDU  # 4.4 mm
DUPLO_STUD_AT = 20 * LDU  # 8.0 mm from the centre, both axes
TUBE_LIFT = 4 * LDU  # 1.6 mm: the centre tube stops this far above the bottom edge


@dataclass(frozen=True)
class DuploSpec(PieceSpec):
    # Radial gap between a stud and the rib beside it. In LDraw 3437 the ribs touch the
    # studs (they run from 32 to 36 LDU off centre; the studs reach 32): with the centre
    # tube they locate a seated brick in x, y and yaw. "snap" keeps a 0.1 mm gap so the
    # contacts do not chatter; "studded", which has no tube, uses 0.4 mm.
    rib_clearance: float = 0.0004
    snap_rib_clearance: float = 0.0001
    # Friction of a brick's surfaces. MuJoCo uses the larger of the two geoms' values, so
    # this is brick-on-brick (ABS on ABS, 0.2 as in BrickSim); the gripper pads (1.6)
    # and the table (1.0) set their own. At 0.45 the stud rims guided a brick in from
    # 1.2 mm off centre when pushed; at 0.2, from 1.6 mm.
    brick_friction: float = 0.2
    # How a real Duplo brick holds ("snap" collision model). Underneath, a hollow centre
    # tube (LDraw stud8) starts 1.6 mm above the bottom edge and is pinched by the four
    # hollow studs of the brick below. Tube and studs overlap by about a tenth of a
    # millimetre, so pushing the tube between them makes the studs and the tube flex; the
    # flex presses them together, and friction on that pressure is the clutch. So a brick
    # set on another sinks freely only until the tube meets the stud tops -- it then sits
    # ~2.8 mm up, loose, until pushed -- and it takes the clutch force to push it the rest
    # of the way down, and the same force to pull it off again.
    #
    # The flex itself cannot be simulated at this time step: a 4.5 g brick on a fit that
    # stiff rings at ~1 kHz, faster than the 600 Hz physics, and a compliant contact that
    # stiff falls straight through. So the geometry is real (tube, studs, ribs; the tube
    # sits `tube_clearance` inside the studs and centres the brick), and the grip the flex
    # produces is applied as dry friction between the two bricks (`SO101StackEnv._update_fit`):
    # zero until the tube reaches the stud tops, rising over `fit_lead_in` as the tube
    # rides over the rounded stud rims and spreads them, then `fit_force` all the way down.
    # It acts through a tendon between the brick centres, which MuJoCo's solver handles
    # implicitly (an explicit force on a body this light was ~300x too stiff).
    # Measured in the sim: a brick let go just above the studs sits ~2.1 mm up (the
    # friction constraint cannot be stiffer than two physics steps, so a falling brick
    # slips ~0.7 mm past where the tube meets the studs before it grips); ~3.5 N pushes
    # it home; pulling it off takes ~3.6 N; creep under its own weight is ~0.003 mm/s.
    #
    # fit_force: the physics papers put LEGO's per-contact friction limit at 0.7-1 N
    # (BrickSim: mu 0.2, mu*F0 0.7 N; StableLego: T 0.98 N); a Duplo 2x2 has four
    # tube-stud contacts. That is an estimate for Duplo, not a measurement.
    fit_force: float = 3.5  # N
    fit_lead_in: float = 0.0005  # m
    tube_clearance: float = 0.00005  # m, radial; keeps the tube's contacts from chattering
    # Rounded rim on each stud top. Real Duplo studs are only slightly rounded; with this
    # a brick set down up to ~1.6 mm off centre is guided in by the push, and one ~2.5 mm
    # off sits on top of the studs instead (a 1.2 mm dome seated even that, too kindly).
    stud_cap: float = 0.0005

    @property
    def fit_start(self) -> float:
        """Height above seated at which the centre tube meets the stud tops."""
        return DUPLO_STUD_H - TUBE_LIFT

    def asset_xml(self, meshdir: Path) -> str:
        from .ldraw import ensure_part_mesh

        path = ensure_part_mesh(self.ldraw_part, meshdir)
        return f'<mesh name="ldraw_{self.ldraw_part}" file="{path.name}" inertia="shell"/>'

    def body_xml(self, name: str, color: str, collision: str) -> str:
        rgba = self.rgba(color)
        half = self.height / 2.0
        # ABS is rigid: only the fit (studs and tube) gives, and that is modelled as friction.
        # With softer contact impedance (0.95-0.99) an 8 N press sank the bricks into each
        # other and into the table by 0.2-0.6 mm, visibly; at 0.99-0.999, ~0.03 mm.
        mat = (
            f'condim="4" friction="{self.brick_friction} 0.02 0.0002" '
            'solimp="0.99 0.999 0.0005" solref="0.004 1"'
        )
        col = f'group="3" rgba="{rgba}" {mat}'
        parts = [
            f'<geom name="{name}_visual" type="mesh" mesh="ldraw_{self.ldraw_part}" rgba="{rgba}" '
            f'contype="0" conaffinity="0" group="2" mass="0"/>'
        ]

        # Centre site: the anchor for the press-fit tendons (see scene.build_scene_xml).
        parts.append(f'<site name="{name}_c" size="0.001" group="5"/>')
        if collision == "solid":
            parts.append(
                f'<geom name="{name}_body" type="box" size="{_f(DUPLO_W / 2, DUPLO_W / 2, half)}" {col}/>'
            )
        elif collision in ("studded", "snap"):
            parts += self._studded_geoms(name, col, snap=collision == "snap")
        else:
            raise ValueError(f"unknown collision model {collision!r}; use 'snap', 'studded' or 'solid'")

        return f"""
        <body name="block_{name}" pos="0 0 {half:.4f}">
            <freejoint name="block_{name}_free"/>
            {self._inertial()}
            {chr(10).join("            " + p for p in parts)}
        </body>"""

    def _studded_geoms(self, name: str, col: str, snap: bool = False) -> list[str]:
        half_w, half_h, t = DUPLO_W / 2, self.height / 2, DUPLO_WALL
        cavity_top = half_h - t  # underside of the top plate
        wall_half_h = (cavity_top + half_h) / 2  # walls run from the bottom to the plate
        wall_zc = cavity_top - wall_half_h
        inner = half_w - t  # inner face of each wall

        g = [
            # Top plate.
            f'<geom name="{name}_top" type="box" size="{_f(half_w, half_w, t / 2)}" '
            f'pos="{_f(0, 0, half_h - t / 2)}" {col}/>',
            # Four walls: the cavity is open at the bottom.
            f'<geom name="{name}_wall_px" type="box" size="{_f(t / 2, half_w, wall_half_h)}" '
            f'pos="{_f(half_w - t / 2, 0, wall_zc)}" {col}/>',
            f'<geom name="{name}_wall_nx" type="box" size="{_f(t / 2, half_w, wall_half_h)}" '
            f'pos="{_f(-(half_w - t / 2), 0, wall_zc)}" {col}/>',
            f'<geom name="{name}_wall_py" type="box" size="{_f(inner, t / 2, wall_half_h)}" '
            f'pos="{_f(0, half_w - t / 2, wall_zc)}" {col}/>',
            f'<geom name="{name}_wall_ny" type="box" size="{_f(inner, t / 2, wall_half_h)}" '
            f'pos="{_f(0, -(half_w - t / 2), wall_zc)}" {col}/>',
        ]

        # Ribs: one on each wall beside each stud row. Together they box every stud in
        # from the outside, which locks a seated brick in x, y and yaw.
        stud_outer = DUPLO_STUD_AT + DUPLO_STUD_R  # 12.8 mm from the centre
        rib_face = stud_outer + (self.snap_rib_clearance if snap else self.rib_clearance)
        rib_half_t = (inner - rib_face) / 2
        rib_c = rib_face + rib_half_t
        rib_half_len = 0.0010
        rib_bottom = -half_h + 0.0004
        rib_half_h = (cavity_top - rib_bottom) / 2
        rib_zc = rib_bottom + rib_half_h
        k = 0
        for along in (-DUPLO_STUD_AT, DUPLO_STUD_AT):
            for sign in (-1, 1):
                if snap:
                    # Round-ended ribs: a vertical capsule whose side is the rib face. The
                    # rounded bottom is the rib's lead-in, like the moulded taper on a real
                    # one; a square-ended rib box catches on the stud rims.
                    r = min(rib_half_t, 0.0006)
                    c = rib_face + r
                    cap = f'type="capsule" size="{_f(r, rib_half_h - r)}"'
                    g.append(f'<geom name="{name}_rib{k}" {cap} pos="{_f(sign * c, along, rib_zc)}" {col}/>')
                    g.append(
                        f'<geom name="{name}_rib{k + 1}" {cap} pos="{_f(along, sign * c, rib_zc)}" {col}/>'
                    )
                    k += 2
                    continue
                g.append(
                    f'<geom name="{name}_rib{k}" type="box" size="{_f(rib_half_t, rib_half_len, rib_half_h)}" '
                    f'pos="{_f(sign * rib_c, along, rib_zc)}" {col}/>'
                )
                k += 1
                g.append(
                    f'<geom name="{name}_rib{k}" type="box" size="{_f(rib_half_len, rib_half_t, rib_half_h)}" '
                    f'pos="{_f(along, sign * rib_c, rib_zc)}" {col}/>'
                )
                k += 1

        if snap:
            # Centre tube (LDraw stud8), from the top plate down to TUBE_LIFT above the
            # bottom edge, just inside the four studs' inner faces.
            gap = np.hypot(DUPLO_STUD_AT, DUPLO_STUD_AT) - DUPLO_STUD_R
            tube_bottom = -half_h + TUBE_LIFT
            tube_half = (cavity_top - tube_bottom) / 2
            g.append(
                f'<geom name="{name}_tube" type="cylinder" size="{_f(gap - self.tube_clearance, tube_half)}" '
                f'pos="{_f(0, 0, tube_bottom + tube_half)}" {col}/>'
            )
        # Studs. With `snap`, a cylinder topped by a flattened ellipsoid: the same height,
        # but the rim is rounded off, so an edge landing on it slides toward the centre.
        for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
            x, y = sx * DUPLO_STUD_AT, sy * DUPLO_STUD_AT
            if snap:
                body_h = DUPLO_STUD_H - self.stud_cap
                g.append(
                    f'<geom name="{name}_stud{i}" type="cylinder" size="{_f(DUPLO_STUD_R, body_h / 2)}" '
                    f'pos="{_f(x, y, half_h + body_h / 2)}" {col}/>'
                )
                g.append(
                    f'<geom name="{name}_cap{i}" type="ellipsoid" '
                    f'size="{_f(DUPLO_STUD_R, DUPLO_STUD_R, self.stud_cap)}" '
                    f'pos="{_f(x, y, half_h + body_h)}" {col}/>'
                )
            else:
                g.append(
                    f'<geom name="{name}_stud{i}" type="cylinder" size="{_f(DUPLO_STUD_R, DUPLO_STUD_H / 2)}" '
                    f'pos="{_f(x, y, half_h + DUPLO_STUD_H / 2)}" {col}/>'
                )
        return g


def duplo_2x2() -> DuploSpec:
    return DuploSpec(
        name="duplo_2x2",
        width=DUPLO_W,
        height=DUPLO_H,
        mass=0.0045,  # a real 3437 weighs about 4.5 g
        # A seated brick is held by the studs, so its position error is bounded by the
        # rib clearance. The z tolerance must sit well under the 4.4 mm stud height, so a
        # brick perched on top of the studs is not scored as seated.
        xy_tol=0.003,
        # With the snap fit there is also a "partly on" state: a brick that has been set
        # down but not pushed home is held ~1.2-1.8 mm up by the fit. Seated has to mean
        # pushed home, so the tolerance sits well below that (1.5 mm counted those).
        z_tol=0.0005,
        yaw_tol=float(np.radians(5.0)),
        align_yaw=True,
        # The jaws open ~42 mm around a 32 mm brick; neighbours must clear the fingers.
        min_separation=0.080,
        palette=DUPLO_PALETTE,
        ldraw_part="3437",
        stud_height=DUPLO_STUD_H,
    )


PIECES = {"cube": cube, "duplo_2x2": duplo_2x2}


def wrap_quarter_turn(angle: float) -> float:
    """Wrap an angle into [-45, 45) degrees -- a square footprint repeats every 90."""
    q = np.pi / 2
    return float((angle + q / 2) % q - q / 2)
